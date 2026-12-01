"""Monitor both jobs and recover persistent results even after GPU pods exit."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import zipfile

JOBS=['solar-dinomaly-1201-a','solar-dinomaly-1201-b']


def command(args, timeout=120, include_stderr=False):
    result=subprocess.run(['zb',*args],capture_output=True,text=True,timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:] or result.stdout[-3000:])
    return result.stdout + (result.stderr if include_stderr else "")


def collect(out):
    helper=None
    try:
        response=command(['volume','inspect','qwen38-model-cache','/solar-dinomaly-1130',
                          '--keep','--ttl','30m','--timeout','60s'],timeout=180,include_stderr=True)
        match=re.search(r'(vol-inspect-[\w-]+)',response)
        if not match:raise RuntimeError('Cannot identify result-recovery helper')
        helper=match.group(1)
        command(['exec',helper,'--','python3','-m','pip','install','-q','numpy','scikit-learn'],timeout=300)
        command(['exec',helper,'--','python3','/zb-inspect/solar-dinomaly-1130/code/export_results.py',
                 '--root','/zb-inspect/solar-dinomaly-1130'],timeout=300)
        archive=out/'verified-1201-artifacts.zip'
        command(['cp',f'{helper}:/zb-inspect/solar-dinomaly-1130/verified-1201-artifacts.zip',str(archive)],timeout=300)
        with zipfile.ZipFile(archive) as z:
            if z.testzip():raise RuntimeError('Corrupt result archive')
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in z.namelist()):
                raise RuntimeError('Unsafe archive member')
            z.extractall(out)
        report=json.loads((out/'verified-1201-report.json').read_text())
        if not report['complete']:raise RuntimeError('Result audit is incomplete')
        print('RESULTS_RECOVERED '+str(out),flush=True)
    finally:
        if helper:command(['down',helper,'-y'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--interval',type=int,default=45)
    p.add_argument('--collect-only',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.collect_only:
        collect(a.out);return
    while True:
        rows=[]
        for job in JOBS:
            state=json.loads(command(['status',job,'-o','json']))
            status=str(state.get('status',state.get('detail',{}).get('status','unknown'))).upper()
            try:tail=command(['logs',job]).splitlines()[-3:]
            except RuntimeError:tail=[]
            rows.append(dict(job=job,status=status,tail=tail))
        (a.out/'status.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps(rows),flush=True)
        if any(r['status'] in {'FAILED','DELETED','STOPPED'} for r in rows):
            raise RuntimeError('A training job stopped before verified completion; inspect persistent job.log')
        if all(r['status'] in {'SUCCEEDED','COMPLETED'} for r in rows):
            collect(a.out);return
        time.sleep(a.interval)


if __name__=='__main__':main()
