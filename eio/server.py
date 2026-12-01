"""E-IO HTTP API（只用标准库）。

  GET  /            简单网页，可以直接在浏览器里试
  GET  /health      {"ok": true}
  GET  /info        模型信息：类型、智能体、成功率
  GET  /gen?category=天气&prompt=下雨了&n=5
  POST /gen         JSON: {"category": "天气", "prompt": "下雨了", "n": 5, "ref": "可选参考答案", "mutate": 0}
  POST /ask         JSON: {"category": "台风", "prompt": "台风天能出门吗"}
  POST /aspects     JSON: {"topic": "Claude价值风险", "a": "价值", "b": "风险"}
  POST /reason      JSON: {"topic": "Claude评价", "query": "Claude 评价", "n": 5}  或  {"topic": "Claude评价", "text": "Claude写代码很强"}
                    知识不够先自己补（硬盘 → 网络）、续训，再回答；可以问新类型
"""
import json
import os
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html><meta charset="utf-8"><title>E-IO API</title>
<style>body{font-family:sans-serif;max-width:640px;margin:40px auto;padding:0 16px}input,select,button{font-size:16px;padding:6px;margin:4px 0}
li{margin:6px 0}code{background:#eee;padding:2px 4px}</style>
<h2>E-IO API</h2><p>自选 · 自拼 · 自评 · 篡改 · 抓取 · 演化</p>
<select id=c></select> <input id=p placeholder="题目，比如：外面下雨了" size=30> <button onclick=go()>生成</button>
<ol id=o></ol>
<label><input type=checkbox id=l> 不会就先去学（硬盘 → 网络，然后续训）</label>
<p>调用：<code>GET /gen?category=天气&amp;prompt=下雨了</code> 或 <code>POST /gen</code> JSON <code>{"category":"天气","prompt":"下雨了"}</code></p>
<script>
fetch('info').then(r=>r.json()).then(d=>{for(const c of d.categories){const o=document.createElement('option');o.textContent=c;document.getElementById('c').appendChild(o)}});
function go(){const L=document.getElementById('l').checked;document.getElementById('o').textContent=L?'学习中…':'';fetch(L?'ask':'gen',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({category:document.getElementById('c').value,prompt:document.getElementById('p').value})})
.then(r=>r.json()).then(d=>{const o=document.getElementById('o');o.innerHTML='';for(const r of (d.outputs||[])){const li=document.createElement('li');li.textContent=r.text+'  ('+r.agent+' 可读'+r.read.toFixed(2)+' 贴题'+r.topical.toFixed(2)+')';o.appendChild(li)}if(d.error){o.textContent=d.error}})}
</script>"""


def make_handler(run_dir, store_path=None, roots=None, web=True):
    from .trainer import generate
    lock = threading.Lock()
    with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    from .trainer import World
    world = World.load(run_dir)
    state = {}

    def refresh_info():
        with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        world = World.load(run_dir)
        state["world"] = world
        last = meta["history"][-1] if meta.get("history") else {}
        state["info"] = dict(name=os.path.basename(os.path.normpath(run_dir)) if os.path.basename(os.path.normpath(run_dir)) not in ("eio", "demo") else "E-IO", version=meta.get("version"), categories=world.categories,
                phrases=len(world.vocab), generations=last.get("gen"), epochs=last.get("epochs"),
                agents=[dict(name=a["name"], success=last.get(a["name"] + "_success"),
                             meaning=last.get(a["name"] + "_meaning")) for a in meta["agents"]],
                local_roots=roots or [], web_learning=web)

    refresh_info()

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj, ctype="application/json; charset=utf-8"):
            body = obj.encode("utf-8") if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

        def do_OPTIONS(self):
            self._send(204, "")

        def _gen(self, q):
            cat, prompt = q.get("category"), q.get("prompt")
            if not cat or not prompt:
                return self._send(400, {"error": "需要 category 和 prompt", "categories": state["world"].categories})
            if cat not in state["world"].categories:
                return self._send(400, {"error": f"没有这个类型：{cat}（用 POST /ask 可以让它先去学）",
                                        "categories": state["world"].categories})
            n = max(1, min(int(q.get("n", 5)), 20))
            mut = q.get("mutate")
            with lock:
                res = generate(run_dir, cat, str(prompt)[:200], n=n, ref=q.get("ref"),
                               mutate_rate=float(mut) if mut not in (None, "") else None)
            self._send(200, {"category": cat, "prompt": prompt, "outputs": res})

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE, "text/html; charset=utf-8")
            if u.path == "/health":
                return self._send(200, {"ok": True})
            if u.path == "/info":
                return self._send(200, state["info"])
            if u.path == "/gen":
                return self._gen(q)
            self._send(404, {"error": "not found"})

        def _ask(self, q):
            from .cli import ask, DEF_STORE
            cat, prompt = q.get("category"), q.get("prompt")
            if not cat or not prompt:
                return self._send(400, {"error": "需要 category 和 prompt"})
            logs = []
            with lock:
                rep, res = ask(run_dir, str(cat)[:30], str(prompt)[:200], store_path or DEF_STORE, roots, web,
                               n=max(1, min(int(q.get("n", 5)), 20)), log=lambda m: logs.append(str(m)))
                refresh_info()
            self._send(200, {"category": cat, "prompt": prompt, "learned": rep, "outputs": res, "log": logs[-12:]})

        def _reason(self, q):
            from .cli import DEF_STORE
            from .meaning import Meaning
            from .reason import Reasoner
            from .store import Store
            topic = str(q.get("topic") or "")[:30]
            if not topic:
                return self._send(400, {"error": "需要 topic，可选 text（要推理的原句）、query（先去搜）、n"})
            logs = []
            with lock:
                st = Store(store_path or DEF_STORE)
                if q.get("query") and web:
                    from .browse import SearchBrowser
                    SearchBrowser(st, topic, open_pages=3, log=lambda m: logs.append(str(m))).run([str(q["query"])[:100]])
                if not st.sentences(topic) and not q.get("text"):
                    st.close()
                    return self._send(400, {"error": f"知识库里没有「{topic}」，加 query 先搜"})
                R = Reasoner(st, topic, run=run_dir, log=lambda m: logs.append(str(m)))
                if q.get("text"):
                    cases = [c for c in [R.one(str(q["text"])[:120])] if c]
                    st.db.commit()
                else:
                    cases, _ = R.run_all(n=max(1, min(int(q.get("n", 5)), 20)), must=q.get("must") and [q["must"]])
                concl = R.conclusions()
                st.close()
            self._send(200, {"topic": topic, "cases": cases, "conclusions": concl["rules"], "log": logs[-12:]})

        def _aspects(self, q):
            from .aspects import analyze
            from .cli import DEF_STORE
            from .store import Store
            topic = str(q.get("topic") or "")[:30]
            if not topic:
                return self._send(400, {"error": "需要 topic，可选 a（默认 价值）、b（默认 风险）"})
            with lock:
                st = Store(store_path or DEF_STORE)
                sents = [r[1] for r in st.sentences(topic)]
                st.close()
            r = analyze(sents, str(q.get("a") or "价值")[:10], str(q.get("b") or "风险")[:10])
            if not r:
                return self._send(400, {"error": "相关句子太少，先用 POST /reason 带 query 去搜"})
            self._send(200, {"topic": topic, "lines": r["lines"], "tree": r["tree"], "kinds": r["kinds"]})

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/aspects":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    q = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                except Exception:
                    return self._send(400, {"error": "JSON 格式不对"})
                return self._aspects(q)
            if u.path == "/reason":
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    q = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                except Exception:
                    return self._send(400, {"error": "JSON 格式不对"})
                return self._reason(q)
            if u.path not in ("/gen", "/ask"):
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                q = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except Exception:
                return self._send(400, {"error": "JSON 格式不对"})
            (self._ask if u.path == "/ask" else self._gen)(q)

    return H


def serve(run_dir="runs/eio", host="127.0.0.1", port=8000, store_path=None, roots=None, web=True):
    httpd = ThreadingHTTPServer((host, port), make_handler(run_dir, store_path, roots, web))
    print(f"[E-IO] API 已启动：http://{host}:{port}/   （Ctrl+C 停止）")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
