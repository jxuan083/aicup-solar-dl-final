param([Parameter(Mandatory=$true)][string]$RootDir,[int]$Limit=0,
      [int[]]$Tiles=@(192,128),[string]$RunId='1013')
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
$env:YOLO_CONFIG_DIR=Join-Path $RootDir '.yolo-config'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
Set-Location $RootDir
$out=Join-Path $RootDir "outputs\localization-zoom-sweep-$RunId"
New-Item -ItemType Directory -Force $out | Out-Null
function Save-State([string]$Status,[string]$Message) {
    @{status=$Status;message=$Message;utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $out 'job-state.json')
}
try {
    Save-State 'RUNNING' 'Frozen-checkpoint smaller-tile inference; no training or test-set inference'
    $python=Join-Path $RootDir '.vision-venv\Scripts\python.exe'
    $testArguments=@('-m','unittest','discover','-s','tests','-p','test_localization_ablation.py','-v')
    $p=Start-Process $python -ArgumentList $testArguments -Wait -PassThru `
        -RedirectStandardOutput "$out\tests.stdout.log" -RedirectStandardError "$out\tests.stderr.log"
    if ($p.ExitCode -ne 0) { throw "Localization ablation tests exited $($p.ExitCode)" }
    $tileArguments=@($Tiles | ForEach-Object { "$_" })
    $evalArguments=@('-u','src/localization_zoom_sweep.py','--tiles') + $tileArguments + @('--limit',"$Limit",'--out',$out)
    $p=Start-Process $python -ArgumentList $evalArguments -Wait -PassThru `
        -RedirectStandardOutput "$out\evaluation.stdout.log" -RedirectStandardError "$out\evaluation.stderr.log"
    if ($p.ExitCode -ne 0) { throw "Zoom sweep exited $($p.ExitCode)" }
    Save-State 'SUCCEEDED' 'Completed smaller-tile comparisons on fixed IR validation images'
} catch {
    Save-State 'FAILED' $_.Exception.Message
    throw
}
