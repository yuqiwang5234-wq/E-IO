"""外部 API 老师：把任何"OpenAI 兼容"的接口（OpenAI、DeepSeek、通义、Kimi、OpenRouter、本机 Ollama ...）
接进来，让它给题目写简短答案，存进硬盘知识库，E-IO 再拿这些当训练题。

钥匙（API key）永远不写进代码：
  · 优先读环境变量（默认 E_IO_API_KEY，可在配置里改名）；
  · 或写在本机的 eio_teacher.json 的 "api_key" 里（只在你自己电脑上，别上传）。
"""
import json
import os
import re
import ssl
import urllib.request

CONFIG = "eio_teacher.json"
DEFAULT = dict(base_url="https://api.openai.com/v1", model="gpt-4o-mini", key_env="E_IO_API_KEY", api_key="",
               system="你是老师。用一句简体中文回答，20字以内，不要解释，不要标点以外的符号。", temperature=0.7)


def load(path=CONFIG, **over):
    cfg = dict(DEFAULT)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    cfg.update({k: v for k, v in over.items() if v not in (None, "")})
    return cfg


def save(cfg, path=CONFIG):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)


def _key(cfg):
    return os.environ.get(cfg.get("key_env") or "E_IO_API_KEY") or cfg.get("api_key") or ""


def chat(cfg, prompt, timeout=60):
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    body = json.dumps(dict(model=cfg["model"], temperature=cfg.get("temperature", 0.7),
                           messages=[{"role": "system", "content": cfg["system"]},
                                     {"role": "user", "content": prompt}])).encode("utf-8")
    hdr = {"Content-Type": "application/json", "User-Agent": "E-IO-teacher"}
    k = _key(cfg)
    if k:
        hdr["Authorization"] = f"Bearer {k}"
    req = urllib.request.Request(url, data=body, headers=hdr)
    with urllib.request.urlopen(req, timeout=timeout, context=ssl.create_default_context()) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def clean(ans):
    ans = re.sub(r"\s+", "", ans)
    ans = ans.strip("\"'“”「」")
    return re.split(r"[\n]", ans)[0][:60]


def teach(store, topic, prompts, cfg, log=print):
    """逐题问老师 → 存成 "题目，答案。" 进知识库（来源 teacher），训练时自动拆成自测题。"""
    rows = []
    for p in prompts:
        p = p.strip()
        if not p:
            continue
        try:
            a = clean(chat(cfg, p))
        except Exception as e:
            log(f"  ✗ {p} → 出错：{e}")
            continue
        if not a:
            continue
        s = f"{p.rstrip('？?。')}，{a.rstrip('。')}。"
        rows.append(s)
        log(f"  ✓ {p} → {a}")
    n = store.add_sentences(topic, rows, "teacher")
    return n, rows
