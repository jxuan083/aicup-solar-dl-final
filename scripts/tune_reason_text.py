"""Pick a reason sentence that is robust across every cause category, not just the common one.

F1_TEXT pairs GT with predictions at IoU >= 0.5, scores each pair's reason against that GT
cause category's reference sentences, averages per category, and takes the HARMONIC mean
across categories before rescaling by (raw - 0.30) / 0.40. Three consequences:

  * unmatched predictions are free, so a box that matches nothing cannot move the score
    (which is why crack 125 -> 234 left F1_TEXT at 1.0 -- those boxes matched nothing)
  * a newly matched box CAN move it, and adding 140 matched hotspot boxes cost 0.179
  * the harmonic mean is set by the worst category, and the rescaling amplifies any change
    2.5x, so the rare categories (17 and 31 of 444 hotspots) weigh as much as the common
    ones (201, 195)

So the sentence to submit is the one with the highest MINIMUM across categories, not the
highest average. This measures candidates with the official scorer's own BERTScore
configuration against the train reasons, needing no upload.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

P = Path(__file__).resolve().parent.parent

# Deployed today, for reference: it names the symptom only, while the train reasons almost
# all describe a cause chain (module fracture or microcrack -> damaged conduction path ->
# rising resistance -> heating).
CANDIDATES = {
    "現役": "推測旁路二極體發生異常，導致該區電池串被迫旁通而發熱。",
    "成因鏈-通用": "熱影像顯示該區局部溫度明顯升高，推測導電路徑受損使電阻上升而發熱。",
    "成因鏈-破損與隱裂": "推測模組板破損或電池片隱裂，導電路徑受損並使局部電阻上升，於該處形成明顯熱點。",
    "成因鏈-含電性": "該區出現異常高溫，研判模組板破裂、隱裂或電性異常導致電阻升高而局部過熱。",
    "成因鏈-四因並列": "該處溫度異常升高，推測與模組板破裂、電池片隱裂、電性異常或旁路二極體失效造成的電阻上升有關。",
    "成因鏈-簡短": "模組板破損使導電路徑受損，局部電阻升高而產生熱點。",
}
CRACK_CANDIDATES = {
    "現役": "表層結構出現破裂，模組完整性受損。",
    "成因鏈": "該模組板破裂，裂縫已波及內部導電結構，影響電流路徑的完整性。",
}


def refs_by_cause(modality, label, assign_cause):
    refs = defaultdict(set)
    for path in sorted((P / f"9_16_train_set/train/{modality}/label").glob("*.json")):
        for shape in json.loads(path.read_text())["shapes"]:
            if shape.get("label") == label and shape.get("reason"):
                refs[assign_cause(label, shape["reason"])].add(shape["reason"].strip())
    return {k: sorted(v) for k, v in refs.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="hotspot", choices=("hotspot", "crack"))
    ap.add_argument("--extra", nargs="*", default=[], help="additional sentences to score")
    args = ap.parse_args()

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "aicup_eval", P / "outputs/github-research-1109/aicup_eval.py")
    ae = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ae)
    from bert_score import BERTScorer

    modality = "IR" if args.label == "hotspot" else "EO"
    refs = refs_by_cause(modality, args.label, ae.assign_cause)
    print(f"{args.label}: 成因類別 {len(refs)}")
    for c, r in sorted(refs.items()):
        print(f"  {c:24s} 參考句 {len(r)}")

    pool = dict(CANDIDATES if args.label == "hotspot" else CRACK_CANDIDATES)
    for i, s in enumerate(args.extra, 1):
        pool[f"extra{i}"] = s

    # Same configuration as the official scorer's BERTScore.
    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh",
                        rescale_with_baseline=True)
    causes = sorted(refs)
    cands, pairs = [], []
    for name, sentence in pool.items():
        for c in causes:
            cands.append(sentence)
            pairs.append((name, c))
    _, _, F = scorer.score(cands, [refs[c] for _, c in pairs], batch_size=32)
    table = defaultdict(dict)
    for (name, c), f in zip(pairs, F.tolist()):
        table[name][c] = float(f)

    print(f"\n{'句型':22s} " + " ".join(f"{c.replace('hot_',''):>12s}" for c in causes)
          + f" {'最小':>8s} {'調和平均':>9s} {'F1_TEXT':>8s}")
    rows = []
    for name in pool:
        vals = [table[name][c] for c in causes]
        worst = min(vals)
        raw = len(vals) / sum(1 / v for v in vals) if all(v > 0 for v in vals) else 0.0
        f1 = min(max((raw - 0.30) / 0.40, 0.0), 1.0)
        rows.append((f1, raw, worst, name))
        print(f"{name:22s} " + " ".join(f"{v:>12.4f}" for v in vals)
              + f" {worst:>8.4f} {raw:>9.4f} {f1:>8.4f}")
    rows.sort(reverse=True)
    print(f"\n最佳: {rows[0][3]}  (F1_TEXT {rows[0][0]:.4f}, 最弱類別 {rows[0][2]:.4f})")
    print(f"句子: {pool[rows[0][3]]}")


if __name__ == "__main__":
    main()
