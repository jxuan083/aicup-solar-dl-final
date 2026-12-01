import json
import re
import subprocess
import unittest
from unittest.mock import patch
from watch_results import command


class RecoveryCommandTests(unittest.TestCase):
    def test_helper_identity_can_arrive_on_stderr(self):
        result=subprocess.CompletedProcess([],0,'','inspecting volume via helper vol-inspect-cache-abcd\n')
        with patch('watch_results.subprocess.run',return_value=result):
            output=command(['volume','inspect'],include_stderr=True)
        self.assertEqual(re.search(r'(vol-inspect-[\w-]+)',output).group(1),'vol-inspect-cache-abcd')

    def test_status_json_excludes_diagnostic_stderr(self):
        result=subprocess.CompletedProcess([],0,'{"status":"SUCCEEDED"}','diagnostic message')
        with patch('watch_results.subprocess.run',return_value=result):
            self.assertEqual(json.loads(command(['status']))['status'],'SUCCEEDED')


if __name__=='__main__':unittest.main()
