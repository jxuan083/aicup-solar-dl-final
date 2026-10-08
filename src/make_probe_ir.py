"""Create the IR-only ablation from the existing machine-generated all-panel probe.

This only transforms saved JSON; it does not run inference or scoring.
"""
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / 'submissions/probe1_mask_panels_all.json'
    target = root / 'submissions/probe3_mask_panels_IR_only.json'
    predictions = json.loads(source.read_text())
    assert all('/EO/' in key or '/IR/' in key for key in predictions)
    result = {key: objects if '/IR/' in key else []
              for key, objects in predictions.items()}
    target.write_text(json.dumps(result, ensure_ascii=False))
    print(f'Created {target.name}; preserved all {len(result)} image keys')


if __name__ == '__main__':
    main()
