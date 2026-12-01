import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prepare_weights as weights


class WeightCacheTests(unittest.TestCase):
    def test_valid_cache_does_not_use_network(self):
        with tempfile.TemporaryDirectory() as folder:
            upstream=Path(folder)
            target=upstream/'backbones/weights'/weights.FILENAME
            target.parent.mkdir(parents=True)
            target.write_bytes(b'verified encoder')
            with patch.object(weights,'SHA256',hashlib.sha256(target.read_bytes()).hexdigest()), patch.object(weights.subprocess,'run') as download:
                self.assertEqual(weights.prepare(upstream),target)
                download.assert_not_called()

    def test_partial_download_cannot_replace_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            upstream=Path(folder)
            target=upstream/'backbones/weights'/weights.FILENAME
            target.parent.mkdir(parents=True)
            target.write_bytes(b'old invalid cache')
            def truncated(command,check):
                Path(command[command.index('--output')+1]).write_bytes(b'truncated')
            with patch.object(weights.shutil,'which',return_value='/curl'), patch.object(weights.subprocess,'run',side_effect=truncated):
                with self.assertRaisesRegex(RuntimeError,'checksum mismatch'):
                    weights.prepare(upstream)
            self.assertEqual(target.read_bytes(),b'old invalid cache')

    def test_verified_download_is_promoted_atomically(self):
        with tempfile.TemporaryDirectory() as folder:
            upstream=Path(folder)
            payload=b'full encoder'
            def complete(command,check):
                Path(command[command.index('--output')+1]).write_bytes(payload)
            with patch.object(weights,'SHA256',hashlib.sha256(payload).hexdigest()), patch.object(weights.shutil,'which',return_value='/curl'), patch.object(weights.subprocess,'run',side_effect=complete):
                target=weights.prepare(upstream)
                self.assertEqual(target.read_bytes(),payload)
                self.assertFalse(target.with_suffix('.download').exists())


if __name__=='__main__':
    unittest.main()
