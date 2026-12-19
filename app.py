"""Local demo: python app.py, then open http://127.0.0.1:8000 (needs only numpy and pillow)."""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from src.infer import Predictor

MAX_BYTES = 8_000_000
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Leaf disease demo</title>
<style>:root{color-scheme:light dark;font-family:system-ui,sans-serif}
body{max-width:640px;margin:0 auto;padding:16px}
.warn{background:#fff3cd;color:#333;padding:10px;border-radius:6px}
img{max-width:100%;max-height:320px;margin-top:12px;border-radius:6px}
.bar{height:10px;background:#2e7d32;border-radius:5px}.row{margin:8px 0}</style>
<h1>Leaf disease classifier</h1>
<p class="warn">Educational project only. Trained on lab-style PlantVillage photos of a few
crops; it only knows those classes and may fail on field photos. It is not a substitute for
advice from an agricultural expert.</p>
<input type="file" id="f" accept="image/*"><div id="out"></div>
<script>
const f=document.getElementById('f'),out=document.getElementById('out');
f.onchange=async()=>{
  const file=f.files[0]; if(!file) return;
  out.textContent='Analysing...';
  let res;
  try{const r=await fetch('/predict',{method:'POST',body:file});res=await r.json();
      if(!r.ok) throw new Error(res.error||'Error');}
  catch(e){out.textContent='Error: '+e.message;return;}
  out.textContent='';
  const head=document.createElement('p'); head.style.fontWeight='bold';
  head.textContent=res.confident?'Best match: '+res.top[0].label:
    'Not sure. This may not be a supported leaf, or the photo is unclear.';
  out.append(head);
  res.top.forEach(t=>{const row=document.createElement('div');row.className='row';
    row.append(document.createTextNode(t.label+' - '+(t.prob*100).toFixed(1)+'%'));
    const bar=document.createElement('div');bar.className='bar';
    bar.style.width=(t.prob*100)+'%';row.append(bar);out.append(row);});
  const img=document.createElement('img');img.src=URL.createObjectURL(file);out.append(img);
};
</script></html>"""


def make_handler(predictor):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, kind="application/json"):
            payload = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self.send(200, PAGE, "text/html")
            else:
                self.send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            if self.path != "/predict":
                return self.send(404, json.dumps({"error": "not found"}))
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BYTES:
                return self.send(400, json.dumps({"error": "Send one image under 8 MB."}))
            try:
                result = predictor.predict_bytes(self.rfile.read(length))
            except ValueError as error:
                return self.send(400, json.dumps({"error": str(error)}))
            self.send(200, json.dumps(result))

    return Handler


if __name__ == "__main__":
    path = os.environ.get("MODEL_PATH", "results/model.npz")
    try:
        model = Predictor(path)
    except FileNotFoundError:
        raise SystemExit(f"No model at {path}. Run: python -m src.train")
    port = int(os.environ.get("PORT", 8000))
    print(f"Open http://127.0.0.1:{port}")
    HTTPServer(("127.0.0.1", port), make_handler(model)).serve_forever()
