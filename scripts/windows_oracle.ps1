param([Parameter(Mandatory=$true)][string]$RootDir)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
$env:UV_CACHE_DIR=Join-Path $RootDir '.uv-cache'
Set-Location $RootDir
$outputDir=Join-Path $RootDir 'outputs\oracle-ir-1011'
New-Item -ItemType Directory -Force $outputDir | Out-Null
$state=Join-Path $outputDir 'job-state.json'
function Save-State([string]$Status, [string]$Stage) {
    @{status=$Status;stage=$Stage;utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 $state
}
try {
    Save-State 'RUNNING' 'install-oracle-dependencies'
    $uv=Join-Path $env:LOCALAPPDATA 'hermes\bin\uv.exe'
    $python=Join-Path $RootDir '.venv\Scripts\python.exe'
    $install=Start-Process $uv -ArgumentList @('pip','install','--python',$python,
        'scipy==1.15.3','scikit-image==0.25.2') -Wait -PassThru `
        -RedirectStandardOutput "$outputDir\install.stdout.log" -RedirectStandardError "$outputDir\install.stderr.log"
    if ($install.ExitCode -ne 0) { throw 'Oracle dependencies failed' }
    Save-State 'RUNNING' 'IR-geometry-oracle-not-model-predictions'
    $job=Start-Process $python -ArgumentList @('-u','src/oracle_core.py',
        '--train-dir','9_16_train_set/train','--split-file','data/split.json',
        '--modalities','IR','--workers','4','--out',$outputDir) -Wait -PassThru `
        -RedirectStandardOutput "$outputDir\run.stdout.log" -RedirectStandardError "$outputDir\run.stderr.log"
    if ($job.ExitCode -ne 0) { throw 'IR geometry oracle failed; inspect run.stderr.log' }
    Save-State 'SUCCEEDED' 'IR-only diagnostic; not an EO result or official score'
} catch {
    Save-State 'FAILED' $_.Exception.Message
    throw
}
