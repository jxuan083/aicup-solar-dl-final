import os,sys,json,subprocess,time,argparse
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--worker',action='store_true')
parser.add_argument('--modalities',nargs='+',choices=['IR','EO'],default=['IR','EO'])
args=parser.parse_args()
root=Path('/data/solar/project');os.chdir(root)
if not args.worker:
 log=root/'outputs/full-localization-1022';log.mkdir(parents=True,exist_ok=True)
 with (log/'runner.log').open('ab') as out:
  p=subprocess.Popen([sys.executable,__file__,'--worker','--modalities',*args.modalities],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
 print('LOCALIZATION_RUNNER_PID',p.pid);raise SystemExit
state=root/'outputs/full-localization-1022/job-state.json'
def record(**kw):state.write_text(json.dumps({'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw},indent=2))
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
try:
 for pattern in ('test_panel_labels.py','test_pilot_split.py','test_localization_label_policy.py','test_quad_svd.py'):
  subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p',pattern],env=env,check=True)
 for modality in args.modalities:
  suffix={'IR':'thermo','EO':'rgb'}[modality]
  record(status='RUNNING',modality=modality,epochs=20,train_images=781,val_images=265)
  cmd=[sys.executable,'-u','src/pilot_localization.py','--modality',modality,'--train-count','781','--val-count','265','--epochs','20','--imgsz','960','--batch','8','--source-checkpoint',f'outputs/pilot-1012/models/YOLOv8n_pv_module_{suffix}.pt','--out',f'outputs/full-loc-{modality.lower()}-1022']
  with (root/f'outputs/full-localization-1022/{modality}.log').open('ab') as out:subprocess.run(cmd,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
 record(status='COMPLETED')
except Exception as e:
 record(status='FAILED',error=str(e));raise
