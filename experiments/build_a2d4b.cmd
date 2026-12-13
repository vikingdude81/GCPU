@echo off
set MCVS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.50.35717
set WSDK=C:\Program Files (x86)\Windows Kits\10
set PATH=%PATH%;%MCVS%\bin\Hostx64\x64
set INCLUDE=%MCVS%\include;%WSDK%\Include\10.0.26100.0\ucrt;%WSDK%\Include\10.0.26100.0\um;%WSDK%\Include\10.0.26100.0\shared
set LIB=%MCVS%\lib\x64;%WSDK%\Lib\10.0.26100.0\ucrt\x64;%WSDK%\Lib\10.0.26100.0\um\x64
cd /d C:\Users\akbon\AppData\Local\hermes\cache\scratch\gcpu-x99\experiments
set NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe
for %%A in (sm_86 sm_89 sm_120) do (
  echo ==== %%A ====
  "%NVCC%" -cubin -arch=%%A -Xptxas -v a2d4_dev.cu -o a2d4_%%A.cubin 2>&1 | findstr /C:"entry function" /C:"registers" /C:"stack frame" /C:"error" /C:"fatal"
)
dir /b a2d4_sm_*.cubin
