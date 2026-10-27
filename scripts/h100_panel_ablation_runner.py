"""Fixed 2x2 sampling/view experiment; select by training OOF only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/panel-ablation-1027'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arms = [(mode, fraction) for mode in ('full', 'global-local') for fraction in (.25, .5)]
    state = OUT/'pipeline-state.json'
    def record(status, **extra):
        state.write_text(json.dumps({'status': status, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **extra}, indent=2))
    try:
        subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_eo_cnn_probe.py'], cwd=ROOT, check=True)
        subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_apply_panel_cnn.py'], cwd=ROOT, check=True)
        summaries = {}
        for modality in ('EO', 'IR'):
            results = []
            for mode, fraction in arms:
                name = f'{modality}_{mode}_{int(fraction*100)}'
                destination = OUT/name
                record('RUNNING', arm=name)
                command = [sys.executable, '-u', 'src/eo_cnn_probe.py', '--modality', modality,
                           '--weights', 'models/mobilenet_v3_small-047dcff4.pth',
                           '--candidates', f'data/{modality}_ablation_candidates.json',
                           '--out', str(destination), '--positive-sampling', str(fraction), '--view-mode', mode]
                with (OUT/f'{name}.log').open('w') as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                selection = json.loads((destination/'selection.json').read_text())
                # Deliberately do not read report.json (validation) to choose an arm.
                results.append({'arm': name, 'oof': selection['train_oof'], 'threshold': selection['threshold']})
                model = destination/'model.pt'
                (destination/'model.sha256').write_text(hashlib.sha256(model.read_bytes()).hexdigest()+'\n')
                for cache in destination.glob('*crops.npy'):
                    cache.unlink()
            winner = max(results, key=lambda result: result['oof']['f1'])
            summaries[modality] = {'selection_source': 'Train-scene OOF F1 only; fixed order breaks ties',
                                   'selected_arm': winner['arm'], 'arms': results}
            (OUT/'selection-summary.json').write_text(json.dumps(summaries, indent=2))
        record('SUCCEEDED', selected={m: s['selected_arm'] for m, s in summaries.items()})
    except Exception as error:
        record('FAILED', error=str(error))
        raise


if __name__ == '__main__':
    main()
