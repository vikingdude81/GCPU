@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d C:\Users\akbon\AppData\Local\hermes\cache\scratch\gcpu-x99\experiments
set NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe
for %%A in (sm_86 sm_89 sm_120) do (
  echo ==== %%A ====
  "%NVCC%" -cubin -arch=%%A -Xptxas -v a2d4_dev.cu -o a2d4_%%A.cubin 2>&1 | findstr /C:"entry function" /C:"registers" /C:"stack frame" /C:"error" /C:"fatal"
)
dir /b a2d4_sm_*.cubin
