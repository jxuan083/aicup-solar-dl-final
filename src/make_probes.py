"""Build the rule-probing submissions from the mask baseline and print the expected score under each
aggregation hypothesis (estimated on train; no defects -> text score assumed 0).

    python src/make_probes.py
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import evaluate, load_train_gt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tr = json.load(open(f"{ROOT}/outputs/mask_baseline_train.json"))
te = json.load(open(f"{ROOT}/outputs/mask_baseline_test.json"))
gt = load_train_gt(f"{ROOT}/9_16_train_set/train")

probes = {
    "probe1_mask_panels_all": lambda k, v: v,
    "probe2_mask_panels_EO_only": lambda k, v: v if "/EO/" in k else [],
}
est = {name: evaluate(gt, {k: f(k, v) for k, v in tr.items()})["summary"] for name, f in probes.items()}
hyps = list(next(iter(est.values())))
print("expected total = 0.7 x localisation (train estimate)")
print(f"{'hypothesis':<26}" + "".join(f"{n[:6]:>10}" for n in probes))
for h in hyps:
    print(f"{h:<26}" + "".join(f"{0.7 * est[n][h]:>10.3f}" for n in probes))

keys = sorted(te)
with open(f"{ROOT}/9_30_test_set/test_images.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename"]); [w.writerow([k]) for k in keys]
os.makedirs(f"{ROOT}/submissions", exist_ok=True)
for name, fn in probes.items():
    json.dump({k: fn(k, te[k]) for k in keys}, open(f"{ROOT}/submissions/{name}.json", "w"), ensure_ascii=False)
json.dump({n: {h: 0.7 * est[n][h] for h in hyps} for n in probes}, open(f"{ROOT}/submissions/probe_expected_scores.json", "w"), indent=1)
print("written", list(probes))
