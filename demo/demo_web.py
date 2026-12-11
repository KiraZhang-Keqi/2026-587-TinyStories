"""Live demo in the browser: the same story opening, continued by every model side by side.

Uses only the Python standard library for the web server (no Flask or Gradio).
Each model gets the same opening and the same random seed, so differences come from
the model alone. Text streams token by token into one card per model.

Usage (from the tinystories folder on the GPU machine):
    python demo_web.py out/m1 out/m5 out/m20 out/m90
    python demo_web.py out/m1 out/m5 out/m20 out/m90 out/m20_wide out/m20_deep --port 7860
On a laptop, from the demo_ckpt folder made by slim_ckpt.py:
    python demo_web.py m1 m5 m20 m90 --data_dir data            # picks mps / cpu
Then open http://localhost:7860 (through an SSH tunnel if it runs on the VM).
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import torch
import torch.nn.functional as F

from common import load_meta, load_model, load_tokenizer, pick_device

MODELS, PROMPTS, TOK, EOT, DEVICE, ARGS = [], [], None, None, "cpu", None
GPU_LOCK = threading.Lock()  # one generation at a time


@torch.no_grad()
def generate_side_by_side(prompt, seed, max_new, temperature, top_k):
    """Yield (model_index, kind, payload) while all models write in turn, one token each."""
    ids = [EOT] + TOK.encode(prompt).ids
    states = []
    for _ in MODELS:
        g = torch.Generator()  # sampling on CPU: identical randomness on cuda, mps and cpu
        g.manual_seed(seed)
        states.append({"x": torch.tensor([ids], device=DEVICE), "new": [], "printed": "",
                       "gen": g, "done": False, "secs": 0.0})
    for _ in range(max_new):
        if all(s["done"] for s in states):
            break
        for i, (name, model, n_params, shape) in enumerate(MODELS):
            s = states[i]
            if s["done"]:
                continue
            t0 = time.time()
            logits, _ = model(s["x"][:, -model.config.block_size:])
            logits = logits[:, -1, :].float().cpu() / max(temperature, 1e-6)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=s["gen"])
            s["secs"] += time.time() - t0
            t = nxt.item()
            if t == EOT:
                s["done"] = True
                yield i, "done", {"tokens": len(s["new"]), "tps": len(s["new"]) / max(s["secs"], 1e-9)}
                continue
            s["new"].append(t)
            s["x"] = torch.cat((s["x"], nxt.to(DEVICE)), dim=1)
            text = TOK.decode(s["new"])
            if not text.endswith("�"):  # wait until a multi-byte character is complete
                yield i, "text", text[len(s["printed"]):]
                s["printed"] = text
    for i, s in enumerate(states):
        if not s["done"]:
            yield i, "done", {"tokens": len(s["new"]), "tps": len(s["new"]) / max(s["secs"], 1e-9), "cut": True}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_body(self, body, ctype):
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            return self.send_body(PAGE, "text/html; charset=utf-8")
        if url.path == "/info":
            info = {"device": DEVICE, "prompts": PROMPTS, "seed": ARGS.seed,
                    "max_new_tokens": ARGS.max_new_tokens, "temperature": ARGS.temperature,
                    "models": [{"name": n, "params": p, "shape": s} for n, _, p, s in MODELS]}
            return self.send_body(json.dumps(info), "application/json")
        if url.path == "/generate":
            return self.stream(parse_qs(url.query))
        self.send_error(404)

    def stream(self, q):
        prompt = (q.get("prompt", [""])[0] or PROMPTS[0]).strip()
        seed = int(q.get("seed", [ARGS.seed])[0])
        max_new = min(int(q.get("max", [ARGS.max_new_tokens])[0]), 600)
        temperature = float(q.get("temp", [ARGS.temperature])[0])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if not GPU_LOCK.acquire(blocking=False):
            self.wfile.write(b'event: busy\ndata: {}\n\n')
            return
        try:
            for i, kind, payload in generate_side_by_side(prompt, seed, max_new, temperature, ARGS.top_k):
                msg = json.dumps({"m": i, "kind": kind, "data": payload})
                self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"event: end\ndata: {}\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page pressed Stop or was closed
        finally:
            GPU_LOCK.release()


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>TinyStories - live demo</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#FAF5E9;--ink:#1A1A1A;--muted:#4A4A4A;--accent:#9A3412;--card:#FFFDF7;--line:#E2D6BE;--head:#E8DCC4}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Arial,sans-serif}
header{padding:18px 28px 6px;display:flex;gap:14px;align-items:baseline;flex-wrap:wrap}
h1{font:700 26px/1.2 Georgia,Cambria,serif;margin:0}
.badge{background:#166534;color:#fff;font-size:13px;font-weight:600;padding:3px 10px;border-radius:999px}
.sub{color:var(--muted);font-size:14px;width:100%}
.bar{padding:6px 28px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.lbl{font-size:13px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
button,input,textarea{font:inherit;font-size:14px}
button{border:1px solid var(--line);background:var(--card);padding:5px 11px;border-radius:8px;cursor:pointer}
button:hover{border-color:var(--accent)}button.on{background:var(--ink);color:#fff}
button.go{background:var(--accent);color:#fff;border-color:var(--accent);font-weight:600;padding:6px 18px}
input{width:90px;padding:5px 8px;border:1px solid var(--line);border-radius:8px;background:var(--card)}
textarea{width:100%;min-height:56px;padding:10px 14px;border:1px solid var(--line);border-radius:10px;background:var(--head);font-size:17px;resize:vertical}
.wrap{padding:4px 28px 12px}
.grid{display:grid;gap:14px;padding:4px 28px 28px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;min-height:320px;display:flex;flex-direction:column}
.card h2{margin:0;font:700 20px/1.2 Georgia,Cambria,serif}.meta{font-size:13px;color:var(--muted);margin:2px 0 10px}
.txt{white-space:pre-wrap;line-height:1.55;flex:1}.txt .p{color:var(--muted)}
.cursor{display:inline-block;width:8px;height:1.05em;background:var(--accent);vertical-align:-2px;animation:b 1s steps(1) infinite}@keyframes b{50%{opacity:0}}
.stat{margin-top:10px;font-size:13px;color:var(--muted);border-top:1px dashed var(--line);padding-top:8px;min-height:22px}
#msg{font-size:14px;color:var(--accent)}
</style></head><body>
<header><h1>TinyStories: how small can a story model be?</h1><span class="badge">LIVE · generated now</span>
<div class="sub" id="sub">Loading…</div></header>
<div class="bar"><span class="lbl">Opening</span><span id="pbtns"></span></div>
<div class="wrap"><textarea id="prompt"></textarea></div>
<div class="bar"><span class="lbl">Seed</span><input id="seed" type="number"><button id="newseed">New seed</button>
<span class="lbl" style="margin-left:10px">Temperature</span><input id="temp" type="number" step="0.1" min="0.1" max="2">
<span class="lbl" style="margin-left:10px">Max tokens</span><input id="max" type="number" min="20" max="600">
<button class="go" id="go">▶ Generate</button><button id="stop">Stop</button><span id="msg"></span></div>
<div class="grid" id="grid"></div>
<script>
let INFO=null, es=null, cards=[];
const $=id=>document.getElementById(id);
function fmt(p){return p>=1e6?(p/1e6).toFixed(2)+"M":(p/1e3).toFixed(0)+"K";}
fetch("/info").then(r=>r.json()).then(info=>{
  INFO=info;
  $("sub").textContent=`Every model continues the same opening with the same random seed, so differences come from the model alone. Running on ${info.device}.`;
  $("seed").value=info.seed; $("temp").value=info.temperature; $("max").value=info.max_new_tokens;
  info.prompts.forEach((p,i)=>{const b=document.createElement("button");b.textContent=i+1;b.title=p;b.onclick=()=>{$("prompt").value=p;[...$("pbtns").children].forEach(x=>x.className="");b.className="on";};$("pbtns").appendChild(b);});
  if(info.prompts.length){$("prompt").value=info.prompts[0];$("pbtns").children[0].className="on";}
  build();
});
function build(){
  const g=$("grid"); g.innerHTML=""; g.style.gridTemplateColumns=`repeat(${Math.min(INFO.models.length,4)},minmax(0,1fr))`;
  cards=INFO.models.map(m=>{
    const c=document.createElement("div"); c.className="card";
    const h=document.createElement("h2"); h.textContent=m.name;
    const meta=document.createElement("div"); meta.className="meta"; meta.textContent=`${fmt(m.params)} learned numbers · ${m.shape.replace("x"," layers × ")} wide`;
    const t=document.createElement("div"); t.className="txt";
    const out=document.createElement("span"); const cur=document.createElement("span"); cur.className="cursor"; cur.style.display="none";
    t.append(out,cur); const st=document.createElement("div"); st.className="stat";
    c.append(h,meta,t,st); g.appendChild(c); return {out,cur,st,n:0,t0:0};
  });
}
function stop(){ if(es){es.close();es=null;} cards.forEach(k=>k.cur.style.display="none"); $("go").disabled=false; }
$("stop").onclick=()=>{stop();$("msg").textContent="stopped";};
$("newseed").onclick=()=>{$("seed").value=Math.floor(Math.random()*100000);};
$("go").onclick=()=>{
  stop(); build(); $("msg").textContent="";
  const prompt=$("prompt").value.trim();
  cards.forEach(k=>{const p=document.createElement("span");p.className="p";p.textContent=prompt;k.out.parentNode.insertBefore(p,k.out);k.cur.style.display="inline-block";k.t0=performance.now();});
  const q=new URLSearchParams({prompt,seed:$("seed").value,temp:$("temp").value,max:$("max").value});
  $("go").disabled=true; es=new EventSource("/generate?"+q);
  es.onmessage=e=>{const d=JSON.parse(e.data);const k=cards[d.m];
    if(d.kind==="text"){k.out.textContent+=d.data;k.n++;k.st.textContent=`${k.n} tokens…`;}
    else{k.cur.style.display="none";k.st.textContent=`${d.data.tokens} tokens · ${Math.round(d.data.tps)} tok/s on its own`+(d.data.cut?" · hit max tokens":" · ended the story");}};
  es.addEventListener("end",()=>{stop();$("msg").textContent="done";});
  es.addEventListener("busy",()=>{stop();$("msg").textContent="another generation is running, try again in a moment";});
  es.onerror=()=>{if(es){stop();}};
};
</script></body></html>"""


def main():
    global TOK, EOT, DEVICE, PROMPTS, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="folders that hold ckpt.pt")
    ap.add_argument("--data_dir", default="data/tinystories", help="holds tokenizer.json and meta.json")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--max_new_tokens", type=int, default=250)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only reachable through the SSH tunnel")
    ap.add_argument("--port", type=int, default=7860)
    ARGS = ap.parse_args()

    DEVICE = pick_device(ARGS.device)
    TOK = load_tokenizer(ARGS.data_dir)
    EOT = load_meta(ARGS.data_dir)["eot_id"]
    PROMPTS[:] = json.load(open(ARGS.prompts)) if os.path.exists(ARGS.prompts) else []
    for run in ARGS.runs:
        model, ckpt = load_model(run, DEVICE)
        cfg = ckpt["model_args"]
        name = os.path.basename(os.path.normpath(run))
        MODELS.append((name, model, ckpt["n_params"], f'{cfg["n_layer"]}x{cfg["n_embd"]}'))
        print(f"loaded {name}: {ckpt['n_params'] / 1e6:.2f}M params ({cfg['n_layer']} layers x {cfg['n_embd']})")
    print(f"device: {DEVICE}")
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    print(f"open http://localhost:{ARGS.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
