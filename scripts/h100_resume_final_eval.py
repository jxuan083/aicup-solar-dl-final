from pathlib import Path
import os,sys,json,subprocess,time
root=Path('/data/solar/project');out=root/'outputs/recovery-1022';out.mkdir(parents=True,exist_ok=True)
if '--worker' not in sys.argv:
 with (out/'runner.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,__file__,'--worker'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 print('RECOVERY_RUNNER_PID',p.pid);raise SystemExit
state=root/'outputs/full-localization-1022/job-state.json'
def record(**extra):state.write_text(json.dumps({'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'recovery_box':'pl-solar-recover-h100',**extra},indent=2))
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
try:
 record(status='RUNNING',modality='EO',phase='frozen_final_evaluation',training_epochs_completed=20)
 for pattern in ['test_localization_label_policy.py','test_quad_svd.py']:
  subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p',pattern],cwd=root,env=env,check=True)
 cmd=[sys.executable,'-u','src/pilot_localization.py','--modality','EO','--train-count','781','--val-count','265','--epochs','20','--imgsz','960','--batch','8','--source-checkpoint','outputs/pilot-1012/models/YOLOv8n_pv_module_rgb.pt','--out','outputs/full-loc-eo-1022','--eval-only','--eval-weight','outputs/full-loc-eo-1022/runs/eo_781_20ep/weights/last.pt','--reuse-pretrained-eval']
 with (out/'EO-evaluation.log').open('ab') as log:subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 record(status='COMPLETED',scope='IR and EO final geometry evaluation complete; recovered EO uses original last checkpoint')
 subprocess.run([sys.executable,'/data/solar/integration-runner.py'],cwd=root,env=env,check=True)
 print('RECOVERY_EVALUATION_COMPLETE_INTEGRATION_LAUNCHED',flush=True)
except Exception as e:
 record(status='FAILED',error=str(e));raise
