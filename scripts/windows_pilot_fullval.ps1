param([Parameter(Mandatory=$true)][string]$RootDir)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
$env:YOLO_CONFIG_DIR=Join-Path $RootDir '.yolo-config'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
Set-Location $RootDir
$out=Join-Path $RootDir 'outputs\pilot-fullval-1012'
New-Item -ItemType Directory -Force $out | Out-Null
function Save-State([string]$Status,[string]$Message) {
    @{status=$Status;message=$Message;utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $out 'job-state.json')
}
try {
    Save-State 'RUNNING' 'Frozen model evaluation on all 265 IR validation images; no retraining'
    $python=Join-Path $RootDir '.vision-venv\Scripts\python.exe'
    $evalArguments=@('-u','src/pilot_localization.py','--eval-only','--val-count','265','--out',$out,
        '--source-checkpoint','outputs/pilot-1012/models/YOLOv8n_pv_module_thermo.pt',
        '--eval-weight','outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt')
    $p=Start-Process $python -ArgumentList $evalArguments -Wait -PassThru `
        -RedirectStandardOutput "$out\evaluation.stdout.log" -RedirectStandardError "$out\evaluation.stderr.log"
    if ($p.ExitCode -ne 0) { throw "Evaluation exited $($p.ExitCode)" }
    Save-State 'SUCCEEDED' 'All 265 held-out IR images evaluated; no test inference or submission'
} catch {
    Save-State 'FAILED' $_.Exception.Message
    throw
}
