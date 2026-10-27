"""Run a fixed experiment queue in resumable segments; choose only by raw OOF."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_config(config):
    if config['schema_version'] != 1 or not re.fullmatch(r'[A-Za-z0-9_-]+', config['suite_id']):
        raise ValueError('Unsupported experiment suite')
    if config['recipe']['seed'] != 20261022 or any(config['recipe'][k] < 1 for k in ('epochs', 'steps_per_epoch', 'batch_size')):
        raise ValueError('Invalid fixed recipe')
    ids = [arm['id'] for arm in config['arms']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Duplicate or empty experiment IDs')
    lookup = {arm['id']: arm for arm in config['arms']}
    for arm in config['arms']:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', arm['id']) or arm['modality'] not in ('EO', 'IR') or arm['stage'] not in (1, 2, 3):
            raise ValueError('Invalid experiment ID/modality/stage')
        if not 0 < arm['positive_sampling'] < 1:
            raise ValueError('Invalid sampling fraction')
        if arm['view_mode'] not in ('full', 'highres', 'global-local', 'global-local-overlap'):
            raise ValueError('Invalid view mode')
        if arm['pooling'] not in ('max', 'logmeanexp') or (arm['view_mode'] in ('full', 'highres') and arm['pooling'] != 'max'):
            raise ValueError('Invalid pooling')
        if arm['loss'] not in ('bce', 'focal', 'hard-negative') or arm['augmentation'] not in ('standard', 'thermal-palette'):
            raise ValueError('Invalid loss/augmentation')
        if arm['modality'] != 'IR' and (arm['augmentation'] != 'standard' or arm['palette_diagnostics']):
            raise ValueError('Thermal settings are IR-only')
        reference = arm['compare_to']
        if reference is not None and (reference not in lookup or lookup[reference]['modality'] != arm['modality']):
            raise ValueError('Comparison must reference an existing same-modality arm')
    return config


def make_command(config, arm, out):
    command = ['python', 'src/eo_cnn_probe.py', '--modality', arm['modality'],
               '--weights', config['weights'], '--candidates', config['candidates'][arm['modality']],
               '--split', config['split'], '--train-dir', config['train_dir'], '--out', str(out),
               '--epochs', str(config['recipe']['epochs']), '--steps-per-epoch', str(config['recipe']['steps_per_epoch']),
               '--batch-size', str(config['recipe']['batch_size'])]
    for name in ('positive_sampling', 'view_mode', 'pooling', 'loss', 'augmentation'):
        command += ['--'+name.replace('_', '-'), str(arm[name])]
    if arm['palette_diagnostics']:
        command.append('--palette-diagnostics')
    return command


def execution_identity(root, config, config_path):
    split, weights = root/config['split'], root/config['weights']
    if sha(split) != config['expected_split_sha256'] or sha(weights) != config['expected_weights_sha256']:
        raise ValueError('Frozen split or pretrained weights changed')
    source = {name: sha(root/name) for name in ('src/eo_cnn_probe.py', 'src/defect_linear_probe.py',
                                               'src/evaluate.py', 'scripts/h100_panel_batch_runner.py')}
    digest = hashlib.sha256()
    files = sorted(p for p in (root/config['train_dir']).rglob('*') if p.suffix in ('.jpg', '.json'))
    if not files:
        raise ValueError('Training/validation dataset is missing')
    for path in files:
        digest.update(str(path.relative_to(root)).encode()+b'\0'+sha(path).encode()+b'\0')
    return {'config_sha256': sha(config_path), 'source_sha256': source, 'split_sha256': sha(split),
            'weights_sha256': sha(weights), 'dataset_sha256': digest.hexdigest(),
            'candidate_sha256': {m: sha(root/p) for m, p in config['candidates'].items()}}


def resume_status(destination, identity, arm):
    manifest = destination/'run_manifest.json'
    if not manifest.exists():
        if destination.exists() and any(destination.iterdir()):
            raise ValueError('Unidentified existing output; use a fresh suite directory')
        return 'QUEUED'
    previous = read(manifest)
    if previous['identity'] != identity or previous['arm'] != arm:
        raise ValueError('Resume identity mismatch; refusing to mix different recipes/data/code')
    state = destination/'batch-arm-state.json'
    status = read(state)['status'] if state.exists() else 'INTERRUPTED'
    if status == 'SUCCEEDED':
        if not (destination/'selection.json').exists() or not (destination/'report.json').exists():
            raise ValueError('Completed experiment is missing its reports')
        if sha(destination/'model.pt') != (destination/'model.sha256').read_text().strip():
            raise ValueError('Completed model checksum mismatch')
    return status


def selection_summary(config, out):
    summary = {}
    for modality in ('EO', 'IR'):
        arms = [a for a in config['arms'] if a['modality'] == modality]
        completed = []
        for arm in arms:
            directory = out/arm['id']
            state = directory/'batch-arm-state.json'
            if state.exists() and read(state)['status'] == 'SUCCEEDED':
                # No validation report is read anywhere in this selection function.
                selection = read(directory/'selection.json')
                f1 = float(selection['train_oof']['f1'])
                if not math.isfinite(f1) or not 0 <= f1 <= 1:
                    raise ValueError('Non-finite/invalid train-OOF score')
                completed.append({'arm': arm['id'], 'raw_train_oof_f1': f1, 'threshold': selection['threshold']})
        winner = max(completed, key=lambda row: row['raw_train_oof_f1']) if completed else None
        summary[modality] = {'selection_source': 'Raw train-scene OOF F1 only; fixed config order breaks ties',
                             'selected_arm': winner['arm'] if winner else None,
                             'provisional': len(completed) != len(arms), 'completed': len(completed),
                             'planned': len(arms), 'arms': completed}
    return summary


def export_arm(destination, out):
    archives = out/'archives'
    archives.mkdir(exist_ok=True)
    target = archives/f'{destination.name}.tar'
    with tarfile.open(target.with_suffix('.tmp'), 'w') as archive:
        for path in sorted(destination.iterdir()):
            if path.is_file() and path.suffix in ('.json', '.npz', '.pt', '.sha256', '.log'):
                archive.add(path, arcname=f'{destination.name}/{path.name}')
    target.with_suffix('.tmp').replace(target)
    target.with_suffix('.tar.sha256').write_text(sha(target)+'\n')
    # Only disposable caches are removed; model, reports and scores remain.
    for path in destination.glob('*crops.npy'):
        path.unlink()


@contextmanager
def exclusive_output(out):
    with (out/'.runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another batch runner already owns this output directory') from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=Path('configs/panel_batch_1027.json'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--stage', type=int, choices=(1, 2, 3))
    parser.add_argument('--max-arms', type=int, default=8)
    parser.add_argument('--budget-minutes', type=float, default=80)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if args.max_arms < 1 or args.budget_minutes <= 0:
        parser.error('Batch limits must be positive')
    root = args.root.resolve()
    config_path = args.config if args.config.is_absolute() else root/args.config
    config = validate_config(read(config_path))
    out = args.out.resolve() if args.out else root/'outputs'/config['suite_id']
    selected = [arm for arm in config['arms'] if args.stage is None or arm['stage'] == args.stage]
    plan = {'suite_id': config['suite_id'], 'status': 'QUEUED', 'scope': config['scope'],
            'selection': config['selection'], 'recipe': config['recipe'],
            'counts': {str(stage): sum(a['stage'] == stage for a in config['arms']) for stage in (1, 2, 3)},
            'arms': [{**arm, 'status': 'QUEUED', 'command': make_command(config, arm, f"outputs/{config['suite_id']}/{arm['id']}")}
                     for arm in config['arms']]}
    if args.prepare_only or args.dry_run:
        if args.prepare_only:
            write(out/'queue-plan.json', plan)
        print(json.dumps({'status': 'QUEUED', 'planned': len(config['arms']), 'selected_stage_arms': len(selected),
                          'counts': plan['counts'], 'executes_training': False}, ensure_ascii=False))
        return
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_output(out):
        try:
            identity = execution_identity(root, config, config_path)
            # Audit every existing arm before starting any new GPU work.
            statuses = {arm['id']: resume_status(out/arm['id'], identity, arm) for arm in config['arms']}
        except Exception as error:
            write(out/'pipeline-state.json', {'status': 'FAILED', 'phase': 'input_resume_audit', 'error': str(error)})
            raise
        write(out/'queue-plan.json', plan)
        started = time.monotonic()
        failures, executed = [], 0
        deadline = started+args.budget_minutes*60
        for arm in selected:
            status = statuses[arm['id']]
            if status == 'SUCCEEDED':
                export_arm(out/arm['id'], out)
                continue
            if status == 'FAILED' and not args.retry_failed:
                failures.append(arm['id'])
                continue
            if executed >= args.max_arms or deadline-time.monotonic() < 60:
                break
            destination = out/arm['id']
            command = make_command(config, arm, destination)
            command[0] = sys.executable
            write(destination/'run_manifest.json', {'identity': identity, 'arm': arm, 'command': command})
            write(destination/'batch-arm-state.json', {'status': 'RUNNING'})
            write(out/'pipeline-state.json', {'status': 'RUNNING', 'arm': arm['id'], 'executed_this_segment': executed})
            print('START', arm['id'], flush=True)
            executed += 1
            try:
                with (destination/'training.log').open('ab') as log:
                    subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=max(1, deadline-time.monotonic()))
                if read(destination/'job-state.json')['status'] != 'SUCCEEDED':
                    raise RuntimeError('Training did not report success')
                (destination/'model.sha256').write_text(sha(destination/'model.pt')+'\n')
                write(destination/'batch-arm-state.json', {'status': 'SUCCEEDED'})
                export_arm(destination, out)
                print('SUCCEEDED', arm['id'], flush=True)
            except subprocess.TimeoutExpired:
                write(destination/'batch-arm-state.json', {'status': 'INTERRUPTED', 'reason': 'Segment time budget exceeded'})
                statuses[arm['id']] = 'INTERRUPTED'
                break
            except Exception as error:
                write(destination/'batch-arm-state.json', {'status': 'FAILED', 'error': str(error)})
                failures.append(arm['id'])
                print('FAILED', arm['id'], str(error), flush=True)
            statuses[arm['id']] = read(destination/'batch-arm-state.json')['status']
            write(out/'selection-summary.json', selection_summary(config, out))
        summary = selection_summary(config, out)
        write(out/'selection-summary.json', summary)
        complete = all(s['completed'] == s['planned'] for s in summary.values())
        write(out/'pipeline-state.json', {'status': 'SUCCEEDED' if complete else ('PARTIAL_FAILED' if failures else 'QUEUED'),
              'executed_this_segment': executed, 'failures': failures, 'arm_statuses': statuses,
              'note': 'Completed arms are reusable; interrupted arms restart with the fixed seed/recipe.'})
        if failures:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
