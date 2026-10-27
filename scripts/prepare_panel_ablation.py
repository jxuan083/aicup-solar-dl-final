"""Prepare an offline H100 workdir; no training, test images, or credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_WEIGHTS = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--wheels', type=Path, required=True)
    parser.add_argument('--suite', choices=['batch', 'ablation'], default='batch')
    parser.add_argument('--stage', type=int, choices=(1, 2, 3))
    parser.add_argument('--max-arms', type=int, default=8)
    parser.add_argument('--budget-minutes', type=float, default=80)
    args = parser.parse_args()
    if args.max_arms < 1 or args.budget_minutes <= 0:
        parser.error('Batch limits must be positive')
    if args.suite == 'ablation' and args.stage is not None:
        parser.error('Stages apply only to the batch suite')
    if sha(args.weights) != EXPECTED_WEIGHTS:
        raise ValueError('Unexpected pretrained MobileNet weights')
    wheels = sorted(args.wheels.glob('*.whl'))
    if not wheels or any('manylinux' not in p.name and 'none-any' not in p.name for p in wheels):
        raise ValueError('Provide offline Linux x86_64 Python 3.12 wheels')
    args.out.mkdir(parents=True, exist_ok=True)
    candidates = {'EO': ROOT/'artifacts/experiments/eo-cnn-1022/EO_val_predictions.json',
                  'IR': ROOT/'artifacts/experiments/defect-probe-ir-1019/IR_val_predictions.json'}
    config_path = ROOT/'configs/panel_batch_1027.json'
    config = json.loads(config_path.read_text())
    payload = args.out/'payload.tar'
    with tarfile.open(payload, 'w') as archive:
        for name in ('src', 'tests', 'data/split.json', 'configs/panel_batch_1027.json',
                     'scripts/h100_panel_ablation_runner.py', 'scripts/h100_panel_batch_runner.py', '9_16_train_set/train'):
            archive.add(ROOT/name, arcname=name,
                        filter=lambda item: None if '__pycache__' in item.name else item)
        for modality, source in candidates.items():
            archive.add(source, arcname=f'data/{modality}_ablation_candidates.json')
    shutil.copy2(args.weights, args.out/'mobilenet_v3_small-047dcff4.pth')
    destination = args.out/'wheels'
    destination.mkdir(exist_ok=True)
    for wheel in wheels:
        shutil.copy2(wheel, destination/wheel.name)
    command = ['/tmp/solar/venv/bin/python', 'scripts/h100_panel_batch_runner.py',
               '--max-arms', str(args.max_arms), '--budget-minutes', str(args.budget_minutes)]
    if args.stage is not None:
        command += ['--stage', str(args.stage)]
    if args.suite == 'ablation':
        command = ['/tmp/solar/venv/bin/python', 'scripts/h100_panel_ablation_runner.py']
    manifest = {'scope': 'Train and fixed scene-val only; no competition test', 'suite': args.suite,
                'payload_sha256': sha(payload), 'weights_sha256': EXPECTED_WEIGHTS,
                'wheel_sha256': {p.name: sha(p) for p in wheels},
                'candidate_sources': {m: {'path': str(p.relative_to(ROOT)), 'sha256': sha(p)} for m, p in candidates.items()},
                'selection': 'Raw train-scene 3-fold OOF F1; synthetic palettes and validation are diagnostics only',
                'suite_config_sha256': sha(config_path), 'command': command,
                'arms': config['arms'] if args.suite == 'batch' else [
                    {'view_mode': mode, 'positive_sampling': fraction} for mode in ('full', 'global-local') for fraction in (.25, .5)]}
    (args.out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    bootstrap = '''#!/bin/bash
set -eu
mkdir -p /tmp/solar/project
cd /tmp/solar/project
python - <<'PYVERIFY'
import hashlib,json,pathlib
root=pathlib.Path('/workspace')
manifest=json.loads((root/'manifest.json').read_text())
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()
if sha(root/'payload.tar') != manifest['payload_sha256']:
    raise ValueError('Dataset/source bundle checksum mismatch')
for name, expected in manifest['wheel_sha256'].items():
    if sha(root/'wheels'/name) != expected:
        raise ValueError('Offline dependency checksum mismatch')
PYVERIFY
tar -xf /workspace/payload.tar
mkdir -p models
cp /workspace/mobilenet_v3_small-047dcff4.pth models/
cp /workspace/manifest.json data/offline_manifest.json
python -m venv --system-site-packages /tmp/solar/venv
/tmp/solar/venv/bin/pip install --no-index --find-links /workspace/wheels opencv-python-headless==4.12.0.88 scikit-learn==1.7.2 shapely==2.1.2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
/tmp/solar/venv/bin/python - <<'PYCUDA'
import torch
x=torch.randn(256,256,device='cuda')
print('CUDA_SMOKE',torch.cuda.get_device_name(0),torch.__version__,float((x@x).mean()),flush=True)
PYCUDA
/tmp/solar/venv/bin/python -m unittest discover -s tests -p test_eo_cnn_probe.py
/tmp/solar/venv/bin/python -m unittest discover -s tests -p test_apply_panel_cnn.py
/tmp/solar/venv/bin/python -m unittest discover -s tests -p test_panel_batch_runner.py
/tmp/solar/venv/bin/python - <<'PYLAUNCH'
import json,pathlib,subprocess,time
root=pathlib.Path('/tmp/solar/project')
manifest=json.loads((root/'data/offline_manifest.json').read_text())
suite='panel-batch-1027' if manifest['suite']=='batch' else 'panel-ablation-1027'
out=root/'outputs'/suite
out.mkdir(parents=True,exist_ok=True)
with (out/'pipeline.log').open('ab') as log:
    worker=subprocess.Popen(manifest['command'],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(out/'launch.json').write_text(json.dumps({'pid':worker.pid,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'command':manifest['command']},indent=2))
print('BATCH_LAUNCHED_PID',worker.pid,'OUTPUTS',out,flush=True)
PYLAUNCH
'''
    (args.out/'bootstrap.sh').write_text(bootstrap)
    print('Offline workdir ready:', args.out, 'suite:', args.suite, 'planned:', len(config['arms']) if args.suite == 'batch' else 8)


if __name__ == '__main__':
    main()
