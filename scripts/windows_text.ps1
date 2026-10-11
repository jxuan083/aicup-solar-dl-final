param([Parameter(Mandatory=$true)][string]$RootDir)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
$env:UV_CACHE_DIR=Join-Path $RootDir '.uv-cache'
$env:HF_HOME=Join-Path $RootDir '.hf-cache'
$env:HF_HUB_DISABLE_TELEMETRY='1'; $env:MPLBACKEND='Agg'
Set-Location $RootDir
$out=Join-Path $RootDir 'outputs\text-1011'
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
    $venv=Join-Path $RootDir '.text-venv'; $python=Join-Path $venv 'Scripts\python.exe'
    if (-not (Test-Path $python)) { Run-Step 'create-text-venv' $uv @('venv','--python',$base,$venv) }
    # Small text corpus: CPU wheel avoids downloading a multi-GB CUDA runtime.
    Run-Step 'install-torch' $uv @('pip','install','--python',$python,'torch==2.7.1','--index-url','https://download.pytorch.org/whl/cpu')
    Run-Step 'install-bert-score' $uv @('pip','install','--python',$python,
        'bert-score==0.3.13','transformers==4.48.3','numpy==2.2.6','pandas==2.2.3','matplotlib==3.10.1')
    Run-Step 'environment' $uv @('pip','freeze','--python',$python)
    Run-Step 'selection-tests' $python @('-m','unittest','discover','-s','tests','-p','test_text_selection.py')
    Run-Step 'text-evaluation' $python @('-u','src/text_baseline.py',
        '--train-dir','9_16_train_set/train','--split-file','data/split.json',
        '--device','cpu','--models','bert-base-chinese','bert-base-multilingual-cased','--out',$out)
    Save-State 'SUCCEEDED' 'Both text proxies completed; no leaderboard upload or neural-network training'
} catch {
    Save-State 'FAILED' $_.Exception.Message
    throw
}
