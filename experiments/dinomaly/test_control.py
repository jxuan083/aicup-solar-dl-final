"""Tests target pairing errors and threshold leakage, using synthetic scores only."""
import unittest
import numpy as np
from audit_control import summarize,assert_paired


class ControlAuditTests(unittest.TestCase):
    def test_pairing_rejects_reordered_objects(self):
        a=dict(labels=np.array([0,1]),file_ids=np.array(['a','b']),indices=np.array([3,4]))
        b={k:v[::-1] for k,v in a.items()}
        with self.assertRaises(ValueError):assert_paired(a,b)

    def test_operating_point_is_calibrated_without_validation_tuning(self):
        cal=dict(labels=np.zeros(100),scores=np.arange(100)/100)
        val=dict(labels=np.array([1,1,0,0]),scores=np.array([.99,1.,.99,1.]))
        s=summarize(val,cal)
        self.assertEqual(s['threshold'],.99)
        self.assertEqual((s['true_positives'],s['false_positives']),(1,1))
        self.assertEqual(summarize(dict(labels=val['labels'],scores=val['scores']*10),cal)['threshold'],.99)

    def test_negative_only_fold_keeps_false_positives(self):
        s=summarize(dict(labels=np.zeros(2),scores=np.array([0.,2.])),dict(labels=np.zeros(3),scores=np.array([0.,1.,1.])))
        self.assertIsNone(s['average_precision']);self.assertIsNone(s['recall'])
        self.assertEqual(s['false_positives'],1)

    def test_positive_calibration_is_rejected(self):
        with self.assertRaises(ValueError):summarize(dict(labels=np.array([0,1]),scores=np.array([0.,1.])),dict(labels=np.array([1]),scores=np.array([0.])))


if __name__=='__main__':unittest.main()
