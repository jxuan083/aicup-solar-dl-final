"""Synthetic checks: incomplete studies and negative-only folds stay explicit."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from export_results import audit


class ExportTests(unittest.TestCase):
    def make_study(self, root):
        for budget,steps in [('pilot500-official',500),('full5000-official',5000)]:
            for fold in range(4):
                worker='a' if fold in (0,2) else 'b'
                for arm in ('full','no_noise'):
                    folder=root/f'verified-1201-{worker}'/budget/f'fold{fold}'/arm
                    folder.mkdir(parents=True)
                    y=np.array([0,0] if fold==2 else [0,1]); scores=np.array([.2,.4])
                    protocol=dict(steps=steps,seed=1,smoke_only=False,fold=fold,arm=arm,
                        fit_images=['fit'],calibration_images=['cal'],validation_images=['val'],
                        validation_panels=2,validation_cracks=int(y.sum()))
                    for key in ('split_sha256','official_groups_sha256','validation_manifest_sha256','fit_manifest_sha256','calibration_manifest_sha256','runner_sha256'):
                        protocol[key]=str(fold)
                    values=dict(average_precision=float(average_precision_score(y,scores)) if fold!=2 else None,
                        auroc=float(roc_auc_score(y,scores)) if fold!=2 else None,
                        false_positives=1 if fold==2 else 0,positives=int(y.sum()),samples=2)
                    (folder/'protocol.json').write_text(json.dumps(protocol))
                    (folder/'metrics.json').write_text(json.dumps(dict(threshold=.3,conditions={c:values for c in ('native','short_side85','short_side42')})))
                    np.savez(folder/'calibration_scores.npz',labels=np.array([0,0]),scores=np.array([.1,.3]))
                    for c in ('native','short_side85','short_side42'):
                        np.savez(folder/f'{c}_scores.npz',labels=y,scores=scores)

    def test_negative_fold_counts_in_false_positives(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.make_study(root)
            result=audit(root)
            self.assertTrue(result['complete']); self.assertEqual(len(result['rows']),48)
            for x in result['aggregates']:
                self.assertEqual(x['macro_ap_positive_folds'],1.)
                self.assertEqual(x['false_positives'],1)
                self.assertEqual(x['normals'],5)

    def test_missing_arm_is_not_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.make_study(root)
            (root/'verified-1201-a/full5000-official/fold0/full/metrics.json').unlink()
            with self.assertRaisesRegex(RuntimeError,'Incomplete result'):audit(root)
            self.assertFalse(audit(root,False)['complete'])

    def test_mismatched_validation_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.make_study(root)
            path=root/'verified-1201-a/full5000-official/fold0/full/protocol.json'
            protocol=json.loads(path.read_text());protocol['validation_manifest_sha256']='changed'
            path.write_text(json.dumps(protocol))
            with self.assertRaises(AssertionError):audit(root)


if __name__=='__main__':unittest.main()
