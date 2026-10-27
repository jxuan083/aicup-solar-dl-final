import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import h100_panel_batch_runner as batch


class BatchBoundaryTests(unittest.TestCase):
    def config(self, count=1):
        config = copy.deepcopy(batch.read(ROOT/'configs/panel_batch_1027.json'))
        first = config['arms'][0]
        config['arms'] = [{**first, 'id': f'EO_arm{i}', 'compare_to': None} for i in range(count)]
        return config

    def test_fixed_queue_has_valid_28_unique_arms_and_thermal_settings_only_on_ir(self):
        config = batch.validate_config(batch.read(ROOT/'configs/panel_batch_1027.json'))
        self.assertEqual(len(config['arms']), 28)
        self.assertEqual([sum(a['stage'] == stage for a in config['arms']) for stage in (1, 2, 3)], [8, 12, 8])
        bad = self.config()
        bad['arms'][0]['augmentation'] = 'thermal-palette'
        with self.assertRaisesRegex(ValueError, 'IR-only'):
            batch.validate_config(bad)
        bad = self.config(2)
        bad['arms'][1]['id'] = bad['arms'][0]['id']
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            batch.validate_config(bad)

    def test_selection_ignores_validation_even_when_its_report_is_invalid_json(self):
        config = self.config(2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for i, f1 in enumerate((.8, .7)):
                directory = out/config['arms'][i]['id']
                batch.write(directory/'batch-arm-state.json', {'status': 'SUCCEEDED'})
                batch.write(directory/'selection.json', {'train_oof': {'f1': f1}, 'threshold': .6})
                (directory/'report.json').write_text('DO NOT READ VALIDATION TO SELECT')
            summary = batch.selection_summary(config, out)
            self.assertEqual(summary['EO']['selected_arm'], 'EO_arm0')
            self.assertFalse(summary['EO']['provisional'])
            (out/'EO_arm1/batch-arm-state.json').unlink()
            self.assertTrue(batch.selection_summary(config, out)['EO']['provisional'])

    def test_resume_rejects_wrong_identity_and_damaged_completed_weights(self):
        arm = self.config()['arms'][0]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            batch.write(out/'run_manifest.json', {'identity': {'data': 'old'}, 'arm': arm})
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                batch.resume_status(out, {'data': 'new'}, arm)
            batch.write(out/'batch-arm-state.json', {'status': 'SUCCEEDED'})
            batch.write(out/'selection.json', {})
            batch.write(out/'report.json', {})
            (out/'model.pt').write_bytes(b'weights')
            (out/'model.sha256').write_text('wrong')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                batch.resume_status(out, {'data': 'old'}, arm)

    def run_main(self, root, config, **extra):
        config_path = root/'suite.json'
        batch.write(config_path, config)
        argv = ['runner', '--root', str(root), '--config', str(config_path), '--max-arms', '1']
        for key, value in extra.items():
            argv += ['--'+key.replace('_', '-'), str(value)]
        with patch.object(sys, 'argv', argv), patch.object(batch, 'execution_identity', return_value={'fixed': 'identity'}):
            batch.main()

    def fake_training(self, command, **kwargs):
        out = Path(command[command.index('--out')+1])
        batch.write(out/'selection.json', {'train_oof': {'f1': .4}, 'threshold': .5})
        batch.write(out/'report.json', {'gt_crop_val': {'f1': .99}})
        batch.write(out/'job-state.json', {'status': 'SUCCEEDED'})
        (out/'model.pt').write_bytes(b'fake weights; no model training')
        (out/'train_crops.npy').write_bytes(b'disposable cache')

    def test_segment_restarts_skip_success_and_continue_next_arm_with_archive(self):
        config = self.config(2)
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch.subprocess, 'run', side_effect=self.fake_training) as run:
            root = Path(tmp)
            self.run_main(root, config)
            out = root/'outputs'/config['suite_id']
            self.assertEqual(run.call_count, 1)
            self.assertTrue((out/'archives/EO_arm0.tar').exists())
            self.assertFalse((out/'EO_arm0/train_crops.npy').exists())
            self.assertEqual(batch.read(out/'pipeline-state.json')['status'], 'QUEUED')
            self.run_main(root, config)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(batch.read(out/'pipeline-state.json')['status'], 'SUCCEEDED')
            self.run_main(root, config)
            self.assertEqual(run.call_count, 2)

    def test_failed_arm_is_recorded_and_not_silently_retried(self):
        config = self.config()
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'training')) as run:
            root = Path(tmp)
            with self.assertRaises(SystemExit):
                self.run_main(root, config)
            out = root/'outputs'/config['suite_id']
            self.assertEqual(batch.read(out/'EO_arm0/batch-arm-state.json')['status'], 'FAILED')
            with self.assertRaises(SystemExit):
                self.run_main(root, config)
            self.assertEqual(run.call_count, 1)


if __name__ == '__main__':
    unittest.main()
