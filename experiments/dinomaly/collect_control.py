"""Collect only scores, logs and verified figures from the persistent cloud volume."""
import re
import subprocess
from pathlib import Path
import zipfile


def call(args,timeout=60):
    p=subprocess.run(args,capture_output=True,text=True,timeout=timeout)
    return p,p.stdout+'\n'+p.stderr


def main():
    destination=Path(__file__).resolve().parents[2]/'outputs/dinomaly-control-1203';destination.mkdir(parents=True,exist_ok=True)
    p,message=call(['zb','volume','inspect','qwen38-model-cache','/solar-dinomaly-1130/controlled-nn-1201','--keep','--ttl','30m','--timeout','60s'],90)
    match=re.search(r'(vol-inspect-[\w-]+)',message)
    if not match:raise RuntimeError(message)
    helper=match.group(1)
    try:
        if p.returncode:raise RuntimeError(message)
        p,message=call(['zb','cp',f'{helper}:/zb-inspect/solar-dinomaly-1130/controlled-nn-1201.zip',str(destination/'controlled_results.zip')])
        if p.returncode:raise RuntimeError(message)
        with zipfile.ZipFile(destination/'controlled_results.zip') as z:
            assert z.testzip() is None
            assert 'controlled-nn-1201/DONE.json' in z.namelist()
            assert 'controlled-nn-1201/diagnostics_DONE.json' in z.namelist()
            for name in z.namelist():
                target=(destination/name).resolve()
                assert target.is_relative_to(destination.resolve()) and target.suffix in {'.json','.npz','.txt','.log','.jpg'}
            z.extractall(destination)
        print(destination)
    finally:
        p,message=call(['zb','down',helper,'-y'])
        print('helper_cleanup',p.returncode)
        if p.returncode:raise RuntimeError(message)


if __name__=='__main__':main()
