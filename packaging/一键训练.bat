@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ===== E-IO 一键训练 =====
echo 也可以直接把资料文件夹拖到 E-IO.exe 上。
set /p ROOT=资料文件夹路径（回车=只用已有知识库）: 
set /p GENS=训练几代（回车=20）: 
if "%GENS%"=="" set GENS=20
if "%ROOT%"=="" (
  E-IO.exe quick --generations %GENS%
) else (
  E-IO.exe quick --roots "%ROOT%" --generations %GENS%
)
pause
