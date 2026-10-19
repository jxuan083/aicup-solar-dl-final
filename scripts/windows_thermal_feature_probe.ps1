param([Parameter(Mandatory=$true)][string]$RootDir)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
$env:OMP_NUM_THREADS='4'; $env:OPENBLAS_NUM_THREADS='4'
Set-Location $RootDir
$out='outputs\thermal-fusion-1019'
New-Item -ItemType Directory -Force $out | Out-Null
@{status='RUNNING';utc=[DateTime]::UtcNow.ToString('o')} |
    ConvertTo-Json | Set-Content -Encoding UTF8 "$out\job-state.json"
try {
    $p=Start-Process '.\.vision-venv\Scripts\python.exe' -ArgumentList @('-u',
        'src/thermal_feature_probe.py','--probe-dir','outputs/defect-probe-ir-1019',
        '--thermal-features','outputs/hotspot-1011/features.json',
        '--candidates','outputs/localization-zoom-sweep-1013/B_tile128_quad.json',
        '--out',$out) -Wait -PassThru `
        -RedirectStandardOutput "$out\evaluation.stdout.log" -RedirectStandardError "$out\evaluation.stderr.log"
    if ($p.ExitCode -ne 0) { throw "Thermal feature probe exited $($p.ExitCode)" }
    @{status='SUCCEEDED';utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 "$out\job-state.json"
} catch {
    @{status='FAILED';error=$_.Exception.Message;utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 "$out\job-state.json"
    throw
}
