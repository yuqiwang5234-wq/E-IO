#!/usr/bin/env bash
# 在 Linux / macOS 上打包单文件可执行程序 dist/E-IO
set -e
python3 -m pip install numpy pyinstaller
python3 -m PyInstaller --onefile --console --name E-IO --add-data "models/demo:models/demo" eio_main.py
echo "完成：dist/E-IO"
