
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from .generate import load_model
from .model import KVCache, sample_next
from .tokenizer import BPETokenizer

EOT = "<|endoftext|>"


@torch.no_grad()
def stream(model, tok, prompt, max_new, temperature, top_k, top_p):
    eot = tok.special_id(EOT)
    ids = tok.encode(prompt)[-(model.cfg.max_seq_len - 1):]
    cache = KVCache(model.cfg, 1, "cuda", model.tok_emb.dtype)
    logits, _ = model(torch.tensor([ids], device="cuda"), cache=cache)
    out, emitted = [], ""
    for _ in range(min(max_new, model.cfg.max_seq_len - len(ids))):
        nxt = sample_next(logits[:, -1], temperature, top_k, top_p)
        t = int(nxt)
        if t == eot:
            break
        out.append(t)
        text = tok.decode(out)
        if not text.endswith("�"):
            yield text[len(emitted):]
            emitted = text
        logits, _ = model(nxt, cache=cache)


PAGE = """<!doctype html><meta charset="utf-8"><title>tinylm</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem}
textarea{width:100%;height:5rem;font:inherit}#out{white-space:pre-wrap;border-top:1px solid #ccc;margin-top:1rem;padding-top:1rem}
label{margin-right:1rem}input[type=number]{width:4.5rem}</style>
<h1>tinylm</h1><p>A small language model trained from scratch on TinyStories. Start a story:</p>
<textarea id="p">Once upon a time, there was a little dog named Max.</textarea><br>
<label>temperature <input id="t" type="number" step="0.1" value="0.8"></label>
<label>top-k <input id="k" type="number" value="50"></label>
<label>top-p <input id="q" type="number" step="0.05" value="0.95"></label>
<button id="go">Generate</button><div id="out"></div>
<script>
document.getElementById('go').onclick = async () => {
  const out = document.getElementById('out'); const p = document.getElementById('p').value;
  out.textContent = p;
  const r = await fetch('/generate', {method: 'POST', body: JSON.stringify({prompt: p,
    temperature: +document.getElementById('t').value, top_k: +document.getElementById('k').value,
    top_p: +document.getElementById('q').value})});
  const rd = r.body.getReader(); const dec = new TextDecoder();
  for (;;) { const {done, value} = await rd.read(); if (done) break; out.textContent += dec.decode(value); }
};
</script>"""


def serve(model, tok, port):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            for piece in stream(model, tok, req["prompt"], 300, float(req.get("temperature", 0.8)),
                                int(req.get("top_k", 50)) or None, float(req.get("top_p", 0.95))):
                self.wfile.write(piece.encode())
                self.wfile.flush()

        def log_message(self, *a):
            pass

    print(f"serving on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def repl(model, tok):
    s = {"temp": 0.8, "topk": 50, "topp": 0.95, "len": 200}
    print("Type the start of a story. Commands: /temp x, /topk n, /topp x, /len n, /quit")
    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            return
        if not line:
            continue
        if line.startswith("/"):
            cmd, *val = line[1:].split()
            if cmd == "quit":
                return
            if cmd in s and val:
                s[cmd] = type(s[cmd])(val[0])
            print(s)
            continue
        sys.stdout.write(line)
        for piece in stream(model, tok, line, s["len"], s["temp"], s["topk"], s["topp"]):
            sys.stdout.write(piece)
            sys.stdout.flush()
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/main/best.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--web", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    model, _ = load_model(args.ckpt, "cuda")
    model = model.to(torch.bfloat16)
    if args.web:
        serve(model, tok, args.port)
    else:
        repl(model, tok)


if __name__ == "__main__":
    main()
