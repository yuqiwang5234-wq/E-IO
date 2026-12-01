# PyInstaller 打包入口
import multiprocessing

from eio.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()   # EXE 里多进程用 CPU 必须有这一行
    main()
