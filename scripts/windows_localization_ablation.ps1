param([Parameter(Mandatory=$true)][string]$RootDir,[int]$Limit=0)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
$env:YOLO_CONFIG_DIR=Join-Path $RootDir '.yolo-config'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
Set-Location $RootDir
$out=Join-Path $RootDir 'outputs\localization-ablation-1012'
if ($Limit -gt 0) { $out=Join-Path $RootDir 'outputs\localization-ablation-smoke-1012' }
New-Item -ItemType Directory -Force $out | Out-Null
function Save-State([string]$Status,[string]$Message) {
    @{status=$Status;message=$Message;utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $out 'job-state.json')
}
try {
    Save-State 'RUNNING' 'Frozen model localization ablations; no training or competition test'
    $python=Join-Path $RootDir '.vision-venv\Scripts\python.exe'
    $testArguments=@('-m','unittest','discover','-s','tests','-p','test_localization_ablation.py','-v')
    $p=Start-Process $python -ArgumentList $testArguments -Wait -PassThru `
        -RedirectStandardOutput "$out\tests.stdout.log" -RedirectStandardError "$out\tests.stderr.log"
    if ($p.ExitCode -ne 0) { throw "Ablation safety tests exited $($p.ExitCode)" }
    $evalArguments=@('-u','src/localization_ablation.py','--out',$out,
        '--weight','outputs/pilot-1012/runs/ir_30_5ep/weights/last.pt','--limit',"$Limit")
    $p=Start-Process $python -ArgumentList $evalArguments -Wait -PassThru `
        -RedirectStandardOutput "$out\evaluation.stdout.log" -RedirectStandardError "$out\evaluation.stderr.log"
    if ($p.ExitCode -ne 0) { throw "Ablation evaluation exited $($p.ExitCode)" }
    Save-State 'SUCCEEDED' 'Completed frozen-model comparisons on scene-held-out IR validation images'
} catch {
    Save-State 'FAILED' $_.Exception.Message
    throw
}
