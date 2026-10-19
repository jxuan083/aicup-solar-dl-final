param(
    [Parameter(Mandatory=$true)][string]$RootDir,
    [ValidateSet('IR','EO')][string]$Modality='IR',
    [string]$CandidatePath='',
    [ValidatePattern('^[a-zA-Z0-9_-]*$')][string]$RunName='',
    [string]$FeatureCacheFrom=''
)
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'; $env:TOKENIZERS_PARALLELISM='false'
Set-Location $RootDir
if (-not $RunName) { $RunName='defect-probe-'+$Modality.ToLower()+'-1019' }
$out=Join-Path $RootDir ('outputs\'+$RunName)
New-Item -ItemType Directory -Force $out | Out-Null
if ($FeatureCacheFrom) {
    foreach ($suffix in @('npz','json')) {
        Copy-Item (Join-Path $FeatureCacheFrom ($Modality+'_gt_features.'+$suffix)) $out
    }
}
function Save-State([string]$Status,[string]$Message) {
    @{status=$Status;message=$Message;utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $out 'job-state.json')
}
try {
    Save-State 'RUNNING' 'Frozen visual features; train-scene OOF threshold; no competition test inference'
    $python=Join-Path $RootDir '.vision-venv\Scripts\python.exe'
    $arguments=@('-u','src/defect_linear_probe.py','--encoder','outputs/models/dinov2-small',
        '--modalities',$Modality,'--out',$out)
    if ($Modality -eq 'IR') {
        if (-not $CandidatePath) { $CandidatePath='outputs/localization-zoom-sweep-1013/B_tile128_quad.json' }
        $arguments+=@('--ir-candidates',$CandidatePath,
            '--ir-rule-model','outputs/hotspot-1011/model.json')
    } else {
        $arguments+=@('--eo-candidates','outputs/defect-probe-1019/EO_mask_val.json')
    }
    @{runner_sha256=(Get-FileHash $PSCommandPath -Algorithm SHA256).Hash;
      source_sha256=(Get-FileHash 'src/defect_linear_probe.py' -Algorithm SHA256).Hash;
      modality=$Modality; arguments=$arguments} |
        ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 (Join-Path $out 'run-manifest.json')
    $p=Start-Process $python -ArgumentList $arguments -Wait -PassThru `
        -RedirectStandardOutput "$out\evaluation.stdout.log" -RedirectStandardError "$out\evaluation.stderr.log"
    if ($p.ExitCode -ne 0) { throw "Defect probe exited $($p.ExitCode)" }
    Save-State 'SUCCEEDED' 'Complete fixed validation; no submission generated'
} catch {
    Save-State 'FAILED' $_.Exception.Message
    throw
}
