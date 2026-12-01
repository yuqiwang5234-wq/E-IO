@echo off
chcp 65001 >nul
REM 在 Windows 上打包 E-IO.exe（需要已安装 Python 3.9+）
python -m pip install --upgrade pip
python -m pip install numpy pyinstaller
python -m PyInstaller --onefile --console --name E-IO --add-data "models/demo;models/demo" eio_main.py
echo.
echo 完成：dist\E-IO.exe
pause
