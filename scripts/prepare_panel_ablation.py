"""Prepare an offline H100 workdir; no training, test images, or credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_WEIGHTS = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--wheels', type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != EXPECTED_WEIGHTS:
        raise ValueError('Unexpected pretrained MobileNet weights')
    wheels = sorted(args.wheels.glob('*.whl'))
    if not wheels:
        raise ValueError('Provide offline Linux x86_64 Python 3.12 wheels')
    args.out.mkdir(parents=True, exist_ok=True)
    candidates = {'EO': ROOT/'artifacts/experiments/eo-cnn-1022/EO_val_predictions.json',
                  'IR': ROOT/'artifacts/experiments/defect-probe-ir-1019/IR_val_predictions.json'}
    payload = args.out/'payload.tar'
    with tarfile.open(payload, 'w') as archive:
        for name in ('src', 'tests', 'data/split.json', 'scripts/h100_panel_ablation_runner.py', '9_16_train_set/train'):
            archive.add(ROOT/name, arcname=name,
                        filter=lambda item: None if '__pycache__' in item.name else item)
        for modality, source in candidates.items():
            archive.add(source, arcname=f'data/{modality}_ablation_candidates.json')
    shutil.copy2(args.weights, args.out/'mobilenet_v3_small-047dcff4.pth')
    destination = args.out/'wheels'
    destination.mkdir(exist_ok=True)
    for wheel in wheels:
        shutil.copy2(wheel, destination/wheel.name)
    manifest = {'scope': 'Train and fixed scene-val only; no competition test',
                'payload_sha256': hashlib.sha256(payload.read_bytes()).hexdigest(),
                'weights_sha256': EXPECTED_WEIGHTS,
                'candidate_sources': {m: {'path': str(p.relative_to(ROOT)), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                                      for m, p in candidates.items()},
                'selection': 'Train-scene 3-fold OOF F1; fixed recipe; validation reporting only',
                'arms': [{'view_mode': mode, 'positive_sampling': fraction} for mode in ('full', 'global-local') for fraction in (.25, .5)]}
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    bootstrap = '''#!/bin/bash
set -eu
mkdir -p /tmp/solar/project
cd /tmp/solar/project
python - <<'PYVERIFY'
import hashlib,json,pathlib
root=pathlib.Path('/workspace')
expected=json.loads((root/'manifest.json').read_text())['payload_sha256']
assert hashlib.sha256((root/'payload.tar').read_bytes()).hexdigest()==expected
PYVERIFY
tar -xf /workspace/payload.tar
mkdir -p models
cp /workspace/mobilenet_v3_small-047dcff4.pth models/
python -m venv --system-site-packages /tmp/solar/venv
/tmp/solar/venv/bin/pip install --no-index --find-links /workspace/wheels opencv-python-headless==4.12.0.88 scikit-learn==1.7.2 shapely==2.1.2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
/tmp/solar/venv/bin/python - <<'PYCUDA'
import torch
x=torch.randn(256,256,device='cuda')
print('CUDA_SMOKE',torch.cuda.get_device_name(0),torch.__version__,float((x@x).mean()),flush=True)
PYCUDA
/tmp/solar/venv/bin/python scripts/h100_panel_ablation_runner.py
'''
    (args.out/'bootstrap.sh').write_text(bootstrap)
    print('Offline workdir ready:', args.out)


if __name__ == '__main__':
    main()
