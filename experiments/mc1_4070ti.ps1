$ErrorActionPreference='Continue'
cd C:\Users\akbon\research\a2d4
$env:CUDA_DEVICE_MAX_CONNECTIONS='1'
$p = Start-Process -FilePath .venv\Scripts\python.exe -ArgumentList 'py_a2d4_loader.py','a2d4_sm_89.cubin','--device','0','--blocks','58','--mode','cond','--iters','100','--window','15' -NoNewWindow -PassThru -RedirectStandardOutput mc1.log -RedirectStandardError mc1.err
if (-not $p.WaitForExit(120000)) { $p.Kill(); Write-Output 'HUNG_KILLED rc=timeout' } else { Write-Output ('EXITED rc=' + $p.ExitCode) }
Get-Content mc1.log -Tail 4
