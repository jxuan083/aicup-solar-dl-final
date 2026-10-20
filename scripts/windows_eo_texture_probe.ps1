param([Parameter(Mandatory=$true)][string]$RootDir)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
$env:OMP_NUM_THREADS='4'; $env:OPENBLAS_NUM_THREADS='4'
Set-Location $RootDir
$out='outputs\eo-texture-fusion-1020'
New-Item -ItemType Directory -Force $out | Out-Null
@{status='RUNNING';utc=[DateTime]::UtcNow.ToString('o')} |
    ConvertTo-Json | Set-Content -Encoding UTF8 "$out\job-state.json"
try {
    $p=Start-Process '.\.vision-venv\Scripts\python.exe' -ArgumentList @('-u',
        'src/eo_texture_probe.py','--probe-dir','outputs/defect-probe-eo-1019',
        '--candidates','outputs/defect-probe-1019/EO_mask_val.json',
        '--run-date','2026-10-20','--out',$out) -Wait -PassThru `
        -RedirectStandardOutput "$out\evaluation.stdout.log" -RedirectStandardError "$out\evaluation.stderr.log"
    if ($p.ExitCode -ne 0) { throw "EO texture probe exited $($p.ExitCode)" }
    @{status='SUCCEEDED';utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 "$out\job-state.json"
} catch {
    @{status='FAILED';error=$_.Exception.Message;utc=[DateTime]::UtcNow.ToString('o')} |
        ConvertTo-Json | Set-Content -Encoding UTF8 "$out\job-state.json"
    throw
}
