param([Parameter(Mandatory=$true)][string]$RootDir,[switch]$SkipInstall)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
$env:UV_CACHE_DIR=Join-Path $RootDir '.uv-cache'
$env:YOLO_CONFIG_DIR=Join-Path $RootDir '.yolo-config'
$env:OMP_NUM_THREADS='4'; $env:MKL_NUM_THREADS='4'
Set-Location $RootDir
$out=Join-Path $RootDir 'outputs\pilot-1012'
New-Item -ItemType Directory -Force $out | Out-Null
$state=Join-Path $out 'job-state.json'
$step='initializing'
function Save-State([string]$Status,[string]$Message) {
    @{status=$Status;step=$script:step;message=$Message;utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 $state
}
function Run-Step([string]$Name,[string]$Executable,[string[]]$Arguments) {
    $script:step=$Name; Save-State 'RUNNING' $Name
    $p=Start-Process $Executable -ArgumentList $Arguments -Wait -PassThru `
        -RedirectStandardOutput "$out\$Name.stdout.log" -RedirectStandardError "$out\$Name.stderr.log"
    if ($p.ExitCode -ne 0) { throw "$Name exited $($p.ExitCode)" }
}
try {
    $uv=Join-Path $env:LOCALAPPDATA 'hermes\bin\uv.exe'
    $base=(Get-ChildItem (Join-Path $RootDir '.python') -Filter python.exe -Recurse | Select-Object -First 1).FullName
    $venv=Join-Path $RootDir '.vision-venv'; $python=Join-Path $venv 'Scripts\python.exe'
    if (-not (Test-Path $python)) { Run-Step 'create-vision-venv' $uv @('venv','--python',$base,$venv) }
    if (-not $SkipInstall) {
        Run-Step 'install-cuda' $uv @('pip','install','--python',$python,'torch==2.7.1','torchvision==0.22.1','--index-url','https://download.pytorch.org/whl/cu128')
        Run-Step 'install-vision' $uv @('pip','install','--python',$python,'ultralytics==8.3.230','numpy==2.2.6','opencv-python==4.12.0.88','shapely==2.1.2')
        Run-Step 'environment' $uv @('pip','freeze','--python',$python)
    }
    Run-Step 'gpu-check' $python @('src/pilot_localization.py','--gpu-check','--out',$out)
    $script:step='wait-model-bundle'; Save-State 'RUNNING' 'Waiting for hash-verified author checkpoint archive'
    $until=[DateTime]::UtcNow.AddMinutes(30)
    while (-not (Test-Path (Join-Path $out 'model.ready'))) {
        if ([DateTime]::UtcNow -gt $until) { throw 'Author model bundle not ready after 30 minutes' }
        Start-Sleep -Seconds 5
    }
    Run-Step 'localization-pilot' $python @('-u','src/pilot_localization.py','--out',$out,'--train-count','30','--val-count','20','--epochs','5')
    Save-State 'SUCCEEDED' 'IR-only 30-image pilot and 20-image diagnostic validation completed; no competition test or submission'
} catch {
    Save-State 'FAILED' $_.Exception.Message
    throw
}
