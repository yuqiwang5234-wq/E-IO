"""eio update：从 GitHub Releases 检查新版本并更新。

- EXE 版：下载对应系统的 zip，解出新的 E-IO(.exe)，旁边留一份旧版 E-IO.old(.exe)；
  Windows 上正在运行的 exe 不能直接覆盖，所以写一个小 .bat 等本程序退出后替换。
- 源码版：提示 git pull（不替你改代码）。
只读公开的 Releases 接口，不需要登录。"""
import io
import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from . import __version__

REPO = "yuqiwang5234-wq/E-IO"
API = f"https://api.github.com/repos/{REPO}/releases/latest"


def _get(url, accept="application/vnd.github+json", timeout=30):
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": f"E-IO/{__version__}"})
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return r.read()


def _ver(s):
    s = (s or "").lstrip("vV")
    out = []
    for p in s.split("."):
        n = "".join(ch for ch in p if ch.isdigit())
        out.append(int(n) if n else 0)
    return tuple(out + [0] * (3 - len(out)))


def latest():
    d = json.loads(_get(API))
    return dict(tag=d.get("tag_name"), name=d.get("name"), url=d.get("html_url"),
                assets={a["name"]: a["browser_download_url"] for a in d.get("assets", [])})


def asset_name():
    return "E-IO-Windows.zip" if os.name == "nt" else "E-IO-Linux.zip"


def check(log=print):
    try:
        rel = latest()
    except Exception as e:
        log(f"[更新] 连不上 GitHub：{e}")
        return None
    new = _ver(rel["tag"]) > _ver(__version__)
    log(f"[更新] 当前 {__version__}，最新 {rel['tag']}：{'有新版本' if new else '已经是最新'}")
    return rel if new else None


def update(force=False, log=print):
    rel = check(log)
    if not rel and not force:
        return False
    if rel is None:
        rel = latest()
    if not getattr(sys, "frozen", False):
        log("[更新] 你在用源码版：在仓库目录运行 git pull 即可（或到 Releases 下载 zip）："
            f"\n       {rel['url']}")
        return False
    name = asset_name()
    url = rel["assets"].get(name)
    if not url:
        log(f"[更新] 这个版本没有 {name}，请手动下载：{rel['url']}")
        return False
    log(f"[更新] 下载 {name} …")
    data = _get(url, accept="application/octet-stream", timeout=300)
    exe = sys.executable
    here = os.path.dirname(exe)
    target = os.path.basename(exe)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        member = next((m for m in z.namelist() if os.path.basename(m) == target), None)
        if not member:
            log(f"[更新] zip 里没找到 {target}")
            return False
        tmp = os.path.join(here, target + ".new")
        with z.open(member) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst)
        # 其他文件（README、模型、bat）直接更新；Studio 正在运行时可能失败，跳过
        for m in z.namelist():
            if m.endswith("/") or os.path.basename(m) == target:
                continue
            dest = os.path.join(here, m)
            try:
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with z.open(m) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            except OSError:
                log(f"[更新] 跳过 {m}（可能正在使用）")
    old = os.path.join(here, target.replace(".exe", "") + ".old" + (".exe" if target.endswith(".exe") else ""))
    if os.name == "nt":
        bat = os.path.join(tempfile.gettempdir(), "eio_update.bat")
        with open(bat, "w", encoding="gbk", errors="ignore") as f:
            f.write(f'@echo off\r\nping 127.0.0.1 -n 3 >nul\r\nmove /y "{exe}" "{old}" >nul\r\nmove /y "{tmp}" "{exe}" >nul\r\n'
                    f'echo E-IO 已更新到 {rel["tag"]}（旧版留在 {os.path.basename(old)}）\r\n')
        subprocess.Popen(["cmd", "/c", bat], creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        log(f"[更新] 关闭本窗口后自动替换为 {rel['tag']}。")
    else:
        shutil.move(exe, old)
        shutil.move(tmp, exe)
        os.chmod(exe, 0o755)
        log(f"[更新] 已更新到 {rel['tag']}（旧版留在 {old}）")
    return True
