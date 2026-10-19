param([Parameter(Mandatory=$true)][string]$RootDir)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
$env:YOLO_CONFIG_DIR=Join-Path $RootDir '.yolo-config'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
Set-Location $RootDir
$out=Join-Path $RootDir 'outputs\allpanel-label-1019'
New-Item -ItemType Directory -Force $out | Out-Null
function Save-State([string]$Status,[string]$Message) {
    @{status=$Status;message=$Message;utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $out 'job-state.json')
}
function Run-Step([string]$Name,[string[]]$Arguments) {
    Save-State 'RUNNING' $Name
    $p=Start-Process (Join-Path $RootDir '.vision-venv\Scripts\python.exe') `
        -ArgumentList $Arguments -Wait -PassThru `
        -RedirectStandardOutput "$out\$Name.stdout.log" -RedirectStandardError "$out\$Name.stderr.log"
    if ($p.ExitCode -ne 0) { throw "$Name exited $($p.ExitCode)" }
}
try {
    Run-Step 'train' @('-u','src/pilot_localization.py','--out',$out,
        '--include-defects','--train-count','30','--val-count','20','--epochs','5',
        '--source-checkpoint','outputs/pilot-1012/models/YOLOv8n_pv_module_thermo.pt')
    Run-Step 'fullval' @('-u','src/localization_zoom_sweep.py','--out',"$out\fullval",
        '--infer-full','--tiles','128','--weight',"$out\runs\ir_30_5ep\weights\last.pt")
    Save-State 'SUCCEEDED' 'Whole-panel defect labels included; frozen 265-image val; no competition test'
} catch {
    Save-State 'FAILED' $_.Exception.Message
    throw
}
