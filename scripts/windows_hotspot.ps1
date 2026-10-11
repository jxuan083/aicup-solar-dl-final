param([Parameter(Mandatory=$true)][string]$RootDir, [string]$BundlePath='')

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location $RootDir
$outputDir = Join-Path $RootDir 'outputs\hotspot-1011'
New-Item -ItemType Directory -Force $outputDir | Out-Null
$stateFile = Join-Path $outputDir 'job-state.json'
$step = 'initializing'

function Write-State([string]$Status, [string]$Message) {
    @{ status=$Status; step=$script:step; message=$Message; utc=[DateTime]::UtcNow.ToString('o') } |
        ConvertTo-Json | Set-Content -Encoding UTF8 $stateFile
}

function Invoke-Step([string]$Name, [string]$Executable, [string[]]$ArgumentVector) {
    $script:step = $Name
    Write-State 'RUNNING' $Name
    $process = Start-Process -FilePath $Executable -ArgumentList $ArgumentVector -Wait -PassThru `
        -RedirectStandardOutput (Join-Path $outputDir "$Name.stdout.log") `
        -RedirectStandardError (Join-Path $outputDir "$Name.stderr.log")
    if ($process.ExitCode -ne 0) { throw "$Name exited $($process.ExitCode)" }
}

try {
    Write-State 'RUNNING' 'Installing a project-isolated Python; no existing environment is modified'
    $uv = Join-Path $env:LOCALAPPDATA 'hermes\bin\uv.exe'
    if (-not (Test-Path $uv)) { $uv = (Get-Command uv).Source }
    # Avoid broken interpreter trampolines in the user's default Python installation.
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $RootDir '.python'
    $env:UV_PYTHON_BIN_DIR = Join-Path $RootDir '.python-bin'
    $env:UV_CACHE_DIR = Join-Path $RootDir '.uv-cache'
    Invoke-Step 'install-python' $uv @('python','install','3.12')
    $basePython = (Get-ChildItem $env:UV_PYTHON_INSTALL_DIR -Filter python.exe -Recurse |
                   Select-Object -First 1).FullName
    if (-not $basePython) { throw 'Managed Python executable not found' }
    $venvDir = Join-Path $RootDir '.venv'
    if (-not (Test-Path (Join-Path $venvDir 'Scripts\python.exe'))) {
        Invoke-Step 'create-venv' $uv @('venv','--python',$basePython,$venvDir)
    }
    $python = Join-Path $venvDir 'Scripts\python.exe'
    Invoke-Step 'install-dependencies' $uv @('pip','install','--python',$python,
        'numpy==2.2.6','opencv-python-headless==4.12.0.88','shapely==2.1.2')
    Invoke-Step 'environment' $uv @('pip','freeze','--python',$python)
    if ($BundlePath) {
        $step = 'waiting-for-data'
        Write-State 'WAITING_DATA' 'Dependencies ready; waiting for verified upload marker'
        $deadline = (Get-Date).AddMinutes(30)
        while (-not (Test-Path "$BundlePath.ready")) {
            if ((Get-Date) -gt $deadline) { throw 'Data transfer did not complete within 30 minutes' }
            Start-Sleep -Seconds 5
        }
        Invoke-Step 'extract-data' 'C:\Windows\System32\tar.exe' @('-xzf',$BundlePath,'-C',$RootDir)
    }
    Invoke-Step 'synthetic-tests' $python @('-m','unittest','discover','-s','tests')
    Invoke-Step 'validate-and-export' $python @('-u','src/hotspot_baseline.py',
        '--train-dir','9_16_train_set/train','--split-file','data/split.json',
        '--direction','white-hot','--out',$outputDir,
        '--test-dir','9_30_test_set/test','--test-pred','submissions/probe1_mask_panels_all.json')
    $candidate = Join-Path $outputDir 'candidate_submission.json'
    if (Test-Path $candidate) {
        Invoke-Step 'format-check' $python @('9_16_train_set/make_submission.py','--check',$candidate,
            '--test-images',(Join-Path $RootDir '9_30_test_set\test_images.csv'))
        Write-State 'SUCCEEDED' 'Candidate exported and format checked; no competition upload performed'
    } else {
        Write-State 'SUCCEEDED_NO_EXPORT' 'Scene-validation gate failed; report preserved, no candidate exported'
    }
} catch {
    Write-State 'FAILED' $_.Exception.Message
    throw
}
