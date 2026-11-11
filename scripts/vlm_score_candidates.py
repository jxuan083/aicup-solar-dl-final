"""Zero-shot VLM P(Yes) for every candidate panel; writes runner-compatible scores.npz."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_panel_probe import VLM, make_crop, prompt_text


def valid(points):
    p = np.asarray(points, dtype=np.float32)
    return len(p) >= 3 and min(cv2.minAreaRect(p)[1]) >= .25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--modality', choices=['EO', 'IR'], required=True)
    parser.add_argument('--out', type=Path, required=True, help='Directory; writes candidates_valid.json and applied/scores.npz')
    parser.add_argument('--model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--crop', choices=['rectify', 'context'], default='rectify')
    parser.add_argument('--prompt', default='en_direct')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--min-short-side', type=int, default=448)
    parser.add_argument('--context-margin', type=float, default=.5)
    parser.add_argument('--attn-implementation', default='sdpa')
    args = parser.parse_args()
    raw = json.loads(args.candidates.read_text(encoding='utf-8-sig'))
    kept = {k: [o for o in v if valid(o['points'])] for k, v in raw.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'candidates_valid.json').write_text(json.dumps(kept), encoding='utf-8')
    samples = [{'image': str(args.image_dir / Path(k).name), 'points': np.asarray(o['points'], dtype=np.float32),
                'index': i, 'file_id': Path(k).stem} for k in kept for i, o in enumerate(kept[k])]
    vlm, text = VLM(args), prompt_text(args.modality, args.crop, args.prompt)
    scores, started = np.zeros(len(samples), dtype=np.float32), time.time()
    for start in range(0, len(samples), args.batch_size):
        batch = samples[start:start + args.batch_size]
        scores[start:start + len(batch)] = vlm.score([make_crop(s, args.crop, args) for s in batch], text)
        if (start // args.batch_size) % 50 == 0:
            done = start + len(batch)
            print(f'{done}/{len(samples)} {done / (time.time() - started):.1f}/s', flush=True)
    (args.out / 'applied').mkdir(exist_ok=True)
    np.savez_compressed(args.out / 'applied/scores.npz', scores=scores,
                        file_ids=np.asarray([s['file_id'] for s in samples]),
                        indices=np.asarray([s['index'] for s in samples]))
    (args.out / 'vlm_meta.json').write_text(json.dumps({**vlm.metadata, 'crop': args.crop, 'prompt': args.prompt,
                                                        'n': len(samples), 'seconds': time.time() - started}, indent=1))
    print('DONE', len(samples), flush=True)


if __name__ == '__main__':
    main()
