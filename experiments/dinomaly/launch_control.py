"""Ship this small owned control through the command, avoiding workdir S3 mounts."""
import base64
import gzip
import json
from pathlib import Path
import shlex
import subprocess

here=Path(__file__).resolve().parent
names=['nn_control.py','control-requirements.txt','control_job.sh']
payload=base64.b64encode(gzip.compress(json.dumps({n:(here/n).read_text() for n in names}).encode())).decode()
bootstrap=f'''import base64,gzip,json,pathlib,subprocess
root=pathlib.Path('/cache/solar-dinomaly-1130/code')
root.mkdir(parents=True,exist_ok=True)
for name,body in json.loads(gzip.decompress(base64.b64decode({payload!r}))).items():
    (root/name).write_text(body)
subprocess.run(['bash',str(root/'control_job.sh')],check=True)
'''
subprocess.run(['zb','launch','-k','job','--name','solar-nn-control-1203','--gpu','h100:1',
    '--image','pytorch','--ttl','2h','--max-restarts','0','--volume','pl-aspire-work:/data',
    '--volume','qwen38-model-cache:/cache','--run','python -c '+shlex.quote(bootstrap)],check=True)
