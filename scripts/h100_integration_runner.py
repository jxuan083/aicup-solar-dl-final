"""Wait for localization, then apply frozen CNNs and score both geometry arms.

Runs independently of the chat session. Records files only, sends no messages.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/solar/project'))
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--wait-seconds', type=int, default=18000)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root/'outputs/integrated-1022'
    out.mkdir(parents=True, exist_ok=True)
    if not args.worker:
        with (out/'pipeline.log').open('ab') as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--worker', '--root', str(root), '--wait-seconds', str(args.wait_seconds)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print('INTEGRATION_RUNNER_PID', process.pid)
        return
    state = out/'pipeline-state.json'
    def record(status, **extra):
        temporary = state.with_suffix('.tmp')
        temporary.write_text(json.dumps({'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                       'status': status, **extra}, indent=2))
        temporary.replace(state)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4')
    def run(command):
        subprocess.run([sys.executable, '-u', *map(str, command)], cwd=root, env=env, check=True)
    try:
        deadline = time.monotonic() + args.wait_seconds
        while time.monotonic() < deadline:
            training = json.loads((root/'outputs/full-localization-1022/job-state.json').read_text())
            if training['status'] == 'FAILED':
                raise RuntimeError('Localization failed; inspect training logs')
            if training['status'] == 'COMPLETED':
                break
            record('WAITING_FOR_LOCALIZATION', training=training)
            time.sleep(15)
        else:
            raise TimeoutError('Localization wait exceeded; no inference started')
        run(['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_apply_panel_cnn.py'])
        # Predeclared primary quad plus foreground_quad sensitivity; no val-based selection.
        for geometry in ['quad', 'foreground_quad']:
            for modality in ['IR', 'EO']:
                destination = out/f'{modality}_{geometry}'
                record('CLASSIFYING', modality=modality, geometry=geometry)
                run(['src/apply_panel_cnn.py', '--modality', modality,
                     '--weights', root/f'outputs/{modality.lower()}-cnn-1022/model.pt',
                     '--candidates', root/f'outputs/full-loc-{modality.lower()}-1022/finetuned_last_{geometry}.json',
                     '--image-dir', root/f'9_16_train_set/train/{modality}/image',
                     '--split', root/'data/split.json',
                     '--templates', root/'outputs/text-full-1022/deployment_templates.json',
                     '--out', destination])
            record('EVALUATING', geometry=geometry)
            run(['src/compare_defect_push.py', '--eo', out/f'EO_{geometry}/EO_predictions.json',
                 '--ir', out/f'IR_{geometry}/IR_predictions.json', '--split', root/'data/split.json',
                 '--train-dir', root/'9_16_train_set/train', '--out', out/f'both_new_{geometry}.json'])
        record('COMPLETED', reports=['both_new_quad.json', 'both_new_foreground_quad.json'],
               scope='530 fixed development-val images; frozen thresholds; no test inference or submission')
    except Exception as error:
        record('FAILED', error_type=type(error).__name__, error=str(error))
        raise


if __name__ == '__main__':
    main()
