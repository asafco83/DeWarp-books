#!/usr/bin/env python3
"""
dewarp_gui.py: page-by-page dewarping with a live preview.

Opens in your web browser (it runs only on this computer; nothing is uploaded).
Pick a page, drag the strength slider and see the straightened page update next
to the original. Each page keeps its own setting; pages you don't touch use
"auto". Then export the whole book to a new PDF.

Needs dewarp_pdf.py in the same folder, and the same setup:
    py -m pip install pymupdf pillow numpy onnxruntime
    py -m pip install --no-deps docuwarp

Run:
    py dewarp_gui.py 04.pdf
or just  py dewarp_gui.py  and pick a PDF from the folder in the page.

"Options" holds everything the command-line version can do: the engine, the
border kept around the page (raise it if edges get cut off), which pages to
export, pages to leave untouched at the start, render resolution, JPEG quality,
the output file name, and before/after preview images.

Your settings are saved next to the PDF (04_dewarp.json), so you can stop and
come back later.
"""
import io
import json
import os
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import dewarp_pdf as core
except ImportError:
    sys.exit("dewarp_pdf.py must be in the same folder as dewarp_gui.py")
from PIL import Image

PORT = 8777
DEFAULTS = {"engine": "docuwarp", "margin": 0.08, "pages": "", "skip_first": 0, "quality": 92, "dpi": 300,
            "out": "", "compare": False, "lossless": False}
PREVIEW_H = 1500  # preview height in pixels; the export always uses full resolution


class Book:
    def __init__(self):
        self.lock = threading.RLock()
        self.model_lock = threading.Lock()
        self.engine = None
        self.path = None
        self.doc = None
        self.settings = {}
        self.opts = dict(DEFAULTS)
        self.pd_engine = None
        self.cache = {}  # page -> {"full": (im, dpi), "small": im, "pred": ..., "auto": ...}
        self.export = {"running": False, "done": 0, "total": 0, "out": None, "error": None, "log": []}

    def get_engine(self):
        if self.engine is None:
            self.engine = core.DocuwarpEngine("auto")
        self.engine.margin = float(self.opts["margin"])
        return self.engine

    def get_pd(self):
        if self.pd_engine is None:
            import shutil
            if not shutil.which("page-dewarp"):
                raise RuntimeError("page-dewarp isn't installed. Run:  py -m pip install page-dewarp")
            self.pd_engine = core.PageDewarpEngine()
        return self.pd_engine

    def out_path(self):
        name = (self.opts.get("out") or "").strip() or os.path.splitext(os.path.basename(self.path))[0] + "_dewarped.pdf"
        if not name.lower().endswith(".pdf"):
            name += ".pdf"
        return name if os.path.isabs(name) else os.path.join(os.path.dirname(self.path), name)

    def open(self, path):
        with self.lock:
            path = os.path.abspath(path)
            if not os.path.isfile(path):
                raise ValueError(f"No such file: {path}")
            self.doc = core.fitz.open(path)
            self.path = path
            self.cache = {}
            self.settings = {}
            self.opts = dict(DEFAULTS)
            try:
                with open(self.settings_path(), encoding="utf-8") as f:
                    d = json.load(f)
                self.settings = d.get("pages", {})
                self.opts.update({k: v for k, v in d.get("options", {}).items() if k in DEFAULTS})
            except Exception:
                pass

    def settings_path(self):
        return os.path.splitext(self.path)[0] + "_dewarp.json"

    def save_settings(self):
        with open(self.settings_path(), "w", encoding="utf-8") as f:
            json.dump({"pdf": os.path.basename(self.path), "options": self.opts, "pages": self.settings}, f, indent=1)

    def page(self, i):
        with self.lock:
            c = self.cache.get(i)
            if c is None:
                im, dpi = core.page_image(self.doc, self.doc[i], int(self.opts["dpi"]))
                small = im if im.height <= PREVIEW_H else im.resize(
                    (max(1, round(im.width * PREVIEW_H / im.height)), PREVIEW_H), Image.LANCZOS)
                c = self.cache[i] = {"full": (im, dpi), "small": small}
                if len(self.cache) > 12:  # keep memory in check on long books
                    for k in list(self.cache)[:-12]:
                        if k != i:
                            del self.cache[k]
            return c

    def pred(self, i):
        c = self.page(i)
        if "pred" not in c:
            with self.model_lock:
                if "pred" not in c:
                    c["pred"] = self.get_engine().predict(c["full"][0])
        return c["pred"]

    def auto(self, i):
        c = self.page(i)
        if "auto" not in c:
            pred = self.pred(i)
            with self.model_lock:
                c["auto"] = self.get_engine().auto(c["small"], pred)
        return c["auto"]


B = Book()


def jpeg(im, q=82):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=q)
    return buf.getvalue()


def run_export(default):
    ex = B.export
    try:
        o = dict(B.opts)
        n = len(B.doc)
        pages = core.parse_pages(o.get("pages"), n)
        ex.update(running=True, done=0, total=len(pages), out=None, error=None, log=[])
        eng = B.get_engine() if o["engine"] == "docuwarp" else B.get_pd() if o["engine"] == "page-dewarp" else None
        out_path = B.out_path()
        cmp_dir = os.path.splitext(out_path)[0] + "_previews" if o.get("compare") else None
        if cmp_dir:
            os.makedirs(cmp_dir, exist_ok=True)
        out = core.fitz.open()
        for k, i in enumerate(pages):
            if ex.get("cancel"):
                break
            im, dpi = core.page_image(B.doc, B.doc[i], int(o["dpi"]))
            res, note = im, "kept"
            if eng is not None and i >= int(o.get("skip_first") or 0):
                st = B.settings.get(str(i), default)
                try:
                    with B.model_lock:
                        if o["engine"] == "docuwarp":
                            res = eng.run(im, st)
                        elif st != "keep":
                            res = eng.run(im)
                    note = getattr(eng, "last", None) or "done"
                except Exception as e:
                    note = f"FAILED ({e}), kept original"
            if cmp_dir and res is not im:
                core.side_by_side(im, res, os.path.join(cmp_dir, f"page_{i + 1:04d}.jpg"))
            ex["log"].append(f"page {i + 1}: {note}")
            data = core.encode_page(res, o["quality"], o.get("lossless"))
            p = out.new_page(width=res.width * 72 / dpi, height=res.height * 72 / dpi)
            p.insert_image(p.rect, stream=data)
            ex["done"] = k + 1
        if ex.get("cancel"):
            ex["error"] = "Export stopped"
        else:
            out.save(out_path, deflate=True, garbage=3)
            ex["out"] = out_path
    except Exception as e:
        traceback.print_exc()
        ex["error"] = str(e)
    finally:
        ex["running"] = False
        ex["cancel"] = False


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser dropped a preview it no longer needs (you moved the slider on)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        parts = [unquote(x) for x in u.path.strip("/").split("/") if x]
        try:
            if not parts:
                return self.send(200, PAGE, "text/html; charset=utf-8")
            if parts == ["files"]:
                folder = os.path.dirname(B.path) if B.path else os.getcwd()
                pdfs = sorted(f for f in os.listdir(folder) if f.lower().endswith(".pdf") and not f.lower().endswith("_dewarped.pdf"))
                return self.send(200, {"folder": folder, "files": pdfs})
            if parts == ["info"]:
                if not B.doc:
                    return self.send(200, {"open": False})
                return self.send(200, {"open": True, "name": os.path.basename(B.path), "pages": len(B.doc),
                                       "settings": B.settings, "opts": B.opts,
                                       "outDefault": os.path.basename(B.out_path()) if not B.opts.get("out") else ""})
            if parts[0] == "page" and len(parts) == 3:
                i = int(parts[1])
                c = B.page(i)
                if parts[2] == "orig.jpg":
                    return self.send(200, jpeg(c["small"]), "image/jpeg")
                if parts[2] == "out.jpg":
                    s = q.get("s", "auto")
                    eng = B.opts["engine"]
                    if eng == "none":
                        return self.send(200, jpeg(c["small"]), "image/jpeg")
                    if eng == "page-dewarp":
                        if s == "keep":
                            return self.send(200, jpeg(c["small"]), "image/jpeg")
                        if "pd" not in c:
                            with B.model_lock:
                                c["pd"] = B.get_pd().run(c["small"])
                        return self.send(200, jpeg(c["pd"]), "image/jpeg")
                    if s == "keep":
                        return self.send(200, jpeg(c["small"]), "image/jpeg")
                    if s == "auto":
                        s = B.auto(i)
                        if s is None:
                            return self.send(200, jpeg(c["small"]), "image/jpeg")
                    pred = B.pred(i)
                    with B.model_lock:
                        im = B.get_engine().render(c["small"], pred, float(s), float(B.opts["margin"]))
                    return self.send(200, jpeg(im), "image/jpeg")
                if parts[2] == "auto":
                    a = B.auto(i)
                    return self.send(200, {"auto": a})
            if parts == ["export"]:
                ex = B.export
                return self.send(200, {k: ex[k] for k in ("running", "done", "total", "out", "error")} | {"log": ex["log"][-3:]})
            self.send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            self.send(500, {"error": str(e)})

    def do_POST(self):
        parts = [unquote(x) for x in urlparse(self.path).path.strip("/").split("/") if x]
        try:
            d = self.body()
            if parts == ["open"]:
                name = d.get("file", "")
                folder = os.path.dirname(B.path) if B.path else os.getcwd()
                B.open(name if os.path.isabs(name) else os.path.join(folder, name))
                return self.send(200, {"ok": True})
            if parts[:1] == ["page"] and len(parts) == 2:
                i = int(parts[1])
                v = d.get("value")
                with B.lock:
                    if v in (None, "auto"):
                        B.settings.pop(str(i), None)
                    else:
                        B.settings[str(i)] = v if v == "keep" else round(float(v), 2)
                    B.save_settings()
                return self.send(200, {"ok": True})
            if parts == ["options"]:
                with B.lock:
                    for k, v in d.items():
                        if k not in DEFAULTS:
                            continue
                        if k in ("margin",):
                            v = max(0.0, min(0.4, float(v)))
                        elif k in ("skip_first", "quality", "dpi"):
                            v = int(v)
                        elif k in ("compare", "lossless"):
                            v = bool(v)
                        elif k == "engine" and v not in ("docuwarp", "page-dewarp", "none"):
                            continue
                        else:
                            v = str(v)
                        if k == "dpi" and v != B.opts["dpi"]:
                            B.cache = {}
                        B.opts[k] = v
                    B.save_settings()
                return self.send(200, {"ok": True, "opts": B.opts})
            if parts == ["all"]:
                v = d.get("value")
                with B.lock:
                    for i in range(len(B.doc)):
                        if v in (None, "auto"):
                            B.settings.pop(str(i), None)
                        else:
                            B.settings[str(i)] = v if v == "keep" else round(float(v), 2)
                    B.save_settings()
                return self.send(200, {"ok": True})
            if parts == ["export"]:
                if d.get("cancel"):
                    B.export["cancel"] = True
                    return self.send(200, {"ok": True})
                if not B.export["running"]:
                    threading.Thread(target=run_export, args=("auto",), daemon=True).start()
                return self.send(200, {"ok": True})
            self.send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            self.send(500, {"error": str(e)})


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Dewarp</title>
<style>
:root{--bg:#f4f2ec;--card:#fff;--line:#ddd8cc;--ink:#222;--mute:#777;--acc:#2f6f5e}
*{box-sizing:border-box}body{margin:0;font:14px system-ui,Segoe UI,Arial;background:var(--bg);color:var(--ink);height:100vh;display:flex;flex-direction:column}
header{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:10px 14px;background:var(--card);border-bottom:1px solid var(--line)}
header b{font-size:15px}button,select,input[type=number]{font:inherit;padding:5px 10px;border:1px solid var(--line);border-radius:7px;background:#fff;cursor:pointer}
button.pri{background:var(--acc);color:#fff;border-color:var(--acc)}button:disabled{opacity:.5;cursor:default}
.grp{display:flex;gap:6px;align-items:center}.sep{width:1px;height:26px;background:var(--line)}
input[type=range]{width:220px}#sv{min-width:5.5em;font-variant-numeric:tabular-nums}
main{flex:1;display:grid;grid-template-columns:1fr 1fr;gap:10px;padding:10px;min-height:0}
.pane{background:var(--card);border:1px solid var(--line);border-radius:10px;display:flex;flex-direction:column;min-height:0}
.pane h3{margin:0;padding:6px 10px;font-size:13px;color:var(--mute);font-weight:600;border-bottom:1px solid var(--line)}
.view{flex:1;overflow:auto;position:relative;min-height:0}.view img{display:block;margin:0 auto}
.fit .view img{max-width:100%;max-height:100%;object-fit:contain;height:100%}
.guides .view .wrap{background-image:repeating-linear-gradient(to bottom,transparent 0,transparent 31px,rgba(220,0,0,.28) 31px,rgba(220,0,0,.28) 32px)}
.wrap{position:relative;display:inline-block}.view{text-align:center}.wrap img{mix-blend-mode:multiply}
.fit .wrap{height:100%}.busy{position:absolute;inset:0;display:none;align-items:center;justify-content:center;background:rgba(255,255,255,.55);font-weight:600;color:var(--mute)}
.loading .busy{display:flex}#msg{color:var(--mute)}#strip{display:flex;gap:3px;padding:0 14px 8px;background:var(--card);overflow-x:auto;border-bottom:1px solid var(--line)}
#strip span{min-width:26px;text-align:center;font-size:11px;padding:3px 2px;border-radius:5px;background:#eee;cursor:pointer;color:#555}
#strip span.set{background:#cfe6dc}#strip span.keep{background:#eadfc8}#strip span.cur{outline:2px solid var(--acc);color:#000}
#pick{position:fixed;inset:0;background:rgba(0,0,0,.35);display:none;align-items:center;justify-content:center}
#pick div{background:#fff;padding:18px;border-radius:12px;min-width:360px;max-height:70vh;overflow:auto}#pick button{display:block;width:100%;text-align:left;margin:4px 0}
#opts{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;padding:10px 14px;background:#faf8f2;border-bottom:1px solid var(--line)}#opts[hidden]{display:none}#opts input,#opts select{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:6px}
#bar{height:6px;background:#e5e1d6;border-radius:3px;width:160px;overflow:hidden;display:none}#bar i{display:block;height:100%;background:var(--acc);width:0}
</style></head><body class="fit guides">
<header>
 <b id="name">Dewarp</b><button id="openb">Open PDF…</button><span class="sep"></span>
 <div class="grp"><button id="prev">◀</button>Page <input id="pg" type="number" min="1" value="1" style="width:5em"> / <span id="np">–</span><button id="next">▶</button></div>
 <span class="sep"></span>
 <div class="grp">Strength <input id="s" type="range" min="0" max="1.2" step="0.05" value="1"><span id="sv">auto</span>
  <button id="autob" title="Let it pick the straightest strength for this page">Auto</button>
  <label><input type="checkbox" id="keep"> Keep original</label></div>
 <span class="sep"></span>
 <div class="grp"><button id="allb" title="Use this page's setting on every page">Use on all pages</button>
  <label><input type="checkbox" id="gd" checked> Guide lines</label>
  <label><input type="checkbox" id="fitc" checked> Fit</label></div>
 <span class="sep"></span>
 <div class="grp"><button id="optb">⚙ Options</button><button class="pri" id="exp">Export PDF</button><div id="bar"><i></i></div><span id="msg"></span></div>
</header>
<div id="opts" hidden>
 <label>Engine <select id="o_engine"><option value="docuwarp">Docuwarp (AI, recommended)</option><option value="page-dewarp">page-dewarp (3D sheet, slow, no strength)</option><option value="none">None (just re-pack pages)</option></select></label>
 <label title="Border kept around the page the model finds. Raise it if text or pictures at the edges get cut off.">Margin <input type="range" id="o_margin" min="0" max="0.3" step="0.01"> <span id="o_marginv"></span></label>
 <span class="sep"></span>
 <label title="Which pages to export, e.g. 1-20,35. Empty = all">Export pages <input id="o_pages" placeholder="all" style="width:8em"></label>
 <label title="Leave the first pages (cover, title page) as they are">Skip first <input type="number" id="o_skip" min="0" style="width:4.5em"> pages</label>
 <label title="Resolution for pages that aren't a single scanned image">Render DPI <input type="number" id="o_dpi" min="72" max="1200" step="25" style="width:5.5em"></label>
 <label title="JPEG quality inside the output PDF">Quality <input type="range" id="o_quality" min="50" max="98" step="1"> <span id="o_qualityv"></span></label>
 <label title="Store pages as PNG instead of JPEG: no quality loss at all, larger file"><input type="checkbox" id="o_lossless"> Lossless (max quality)</label>
 <label>Output file <input id="o_out" style="width:16em"></label>
 <label title="Save a before/after image of every exported page into a folder next to the output"><input type="checkbox" id="o_compare"> Save before/after previews</label>
</div>
<div id="strip"></div>
<main><div class="pane"><h3>Original</h3><div class="view" id="v1"><div class="wrap"><img id="i1" alt=""></div></div></div>
<div class="pane" id="p2"><h3 id="h2">Straightened</h3><div class="view" id="v2"><div class="wrap"><img id="i2" alt=""></div><div class="busy">Working…</div><div id="err" style="position:absolute;top:10px;left:10px;right:10px;color:#a33;font-weight:600"></div></div></div></main>
<div id="pick"><div><b>Choose a PDF</b><div class="sm" id="folder" style="color:#777;margin:4px 0 10px"></div><div id="files"></div><button id="pickx">Cancel</button></div></div>
<script>
const $=id=>document.getElementById(id);let N=0,cur=0,S={},tm=null,req=0;
async function j(u,o){const r=await fetch(u,o);return r.json()}
const post=(u,d)=>j(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});
let O={};
function optsUI(outDefault){$('o_engine').value=O.engine;$('o_margin').value=O.margin;$('o_marginv').textContent=Math.round(O.margin*100)+'%';$('o_pages').value=O.pages||'';$('o_skip').value=O.skip_first;$('o_dpi').value=O.dpi;$('o_quality').value=O.quality;$('o_qualityv').textContent=O.quality;$('o_out').value=O.out||'';$('o_out').placeholder=outDefault||'';$('o_compare').checked=!!O.compare;$('o_lossless').checked=!!O.lossless;$('o_quality').disabled=!!O.lossless;engineUI()}
function engineUI(){const d=O.engine==='docuwarp';for(const id of ['s','autob','allb','o_margin'])$(id).disabled=!d;$('h2').textContent=O.engine==='none'?'Output (unchanged)':O.engine==='page-dewarp'?'Straightened (page-dewarp: slow, strength not used)':'Straightened'}
async function setOpt(k,v,re){O[k]=v;const r=await post('/options',{[k]:v});O=r.opts;if(re){engineUI();refresh()}}
async function load(){const i=await j('/info');if(!i.open){pick();return}N=i.pages;S=i.settings||{};O=i.opts||{};optsUI(i.outDefault);$('name').textContent=i.name;$('np').textContent=N;$('pg').max=N;strip();show(0)}
$('optb').onclick=()=>{$('opts').hidden=!$('opts').hidden};
$('o_engine').onchange=()=>setOpt('engine',$('o_engine').value,true);
{let t;$('o_margin').oninput=()=>{$('o_marginv').textContent=Math.round($('o_margin').value*100)+'%';clearTimeout(t);t=setTimeout(()=>setOpt('margin',+$('o_margin').value,true),150)}}
$('o_quality').oninput=()=>{$('o_qualityv').textContent=$('o_quality').value};$('o_quality').onchange=()=>setOpt('quality',+$('o_quality').value);
$('o_pages').onchange=()=>setOpt('pages',$('o_pages').value.trim());$('o_skip').onchange=()=>setOpt('skip_first',+$('o_skip').value||0);
$('o_dpi').onchange=()=>setOpt('dpi',+$('o_dpi').value||300,true);$('o_out').onchange=()=>setOpt('out',$('o_out').value.trim());$('o_compare').onchange=()=>setOpt('compare',$('o_compare').checked);$('o_lossless').onchange=()=>{setOpt('lossless',$('o_lossless').checked);$('o_quality').disabled=$('o_lossless').checked};
function strip(){const s=$('strip');s.textContent='';for(let i=0;i<N;i++){const e=document.createElement('span');e.textContent=i+1;const v=S[i];e.className=(v==='keep'?'keep':v!=null?'set':'')+(i===cur?' cur':'');e.title=v==null?'auto':v==='keep'?'kept as is':'strength '+v;e.onclick=()=>show(i);s.append(e)}}
function setUI(){const v=S[cur];$('keep').checked=v==='keep';$('s').disabled=v==='keep'||O.engine!=='docuwarp';if(v!=null&&v!=='keep'){$('s').value=v;$('sv').textContent=(+v).toFixed(2)}else if(v==null)$('sv').textContent='auto'}
async function show(i){cur=Math.max(0,Math.min(N-1,i));$('pg').value=cur+1;strip();setUI();$('i1').src='/page/'+cur+'/orig.jpg';refresh();
  if(S[cur]==null){const a=await j('/page/'+cur+'/auto');if(S[cur]==null){$('sv').textContent=a.auto==null?'auto (unchanged)':'auto '+a.auto.toFixed(2);if(a.auto!=null)$('s').value=a.auto}}}
function refresh(){const v=S[cur];const s=v==null?'auto':v;const id=++req;$('p2').classList.add('loading');$('err').textContent='';const im=new Image();im.onload=()=>{if(id===req){$('i2').src=im.src;$('p2').classList.remove('loading')}};im.onerror=async()=>{if(id!==req)return;$('p2').classList.remove('loading');let m='Could not make the preview';try{const r=await fetch(im.src);const t=await r.json();m+=': '+t.error}catch(e){}$('err').textContent=m+' (details in the Command Prompt window)'};im.src='/page/'+cur+'/out.jpg?s='+s+'&r='+id}
async function setVal(v){if(v==null)delete S[cur];else S[cur]=v;await post('/page/'+cur,{value:v});strip();setUI();refresh()}
$('s').oninput=()=>{$('sv').textContent=(+$('s').value).toFixed(2);clearTimeout(tm);tm=setTimeout(()=>setVal(+$('s').value),120)};
$('autob').onclick=()=>{setVal(null).then(()=>show(cur))};$('keep').onchange=()=>setVal($('keep').checked?'keep':+$('s').value);
$('prev').onclick=()=>show(cur-1);$('next').onclick=()=>show(cur+1);$('pg').onchange=()=>show($('pg').value-1);
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'&&e.target.type!=='range')return;if(e.key==='PageDown'||(e.key==='ArrowRight'&&e.target.type!=='range'))show(cur+1);if(e.key==='PageUp'||(e.key==='ArrowLeft'&&e.target.type!=='range'))show(cur-1)});
$('allb').onclick=async()=>{const v=S[cur]==null?null:S[cur];if(!confirm('Use '+(v==null?'auto':v==='keep'?'"keep original"':'strength '+v)+' on all '+N+' pages?'))return;await post('/all',{value:v});const i=await j('/info');S=i.settings||{};strip()};
$('gd').onchange=()=>document.body.classList.toggle('guides',$('gd').checked);$('fitc').onchange=()=>document.body.classList.toggle('fit',$('fitc').checked);
$('v1').onscroll=()=>{$('v2').scrollTop=$('v1').scrollTop;$('v2').scrollLeft=$('v1').scrollLeft};$('v2').onscroll=()=>{$('v1').scrollTop=$('v2').scrollTop;$('v1').scrollLeft=$('v2').scrollLeft};
async function pick(){const f=await j('/files');$('folder').textContent=f.folder;const b=$('files');b.textContent='';if(!f.files.length)b.textContent='No PDF files in this folder.';for(const n of f.files){const e=document.createElement('button');e.textContent=n;e.onclick=async()=>{$('pick').style.display='none';await post('/open',{file:n});load()};b.append(e)}$('pick').style.display='flex'}
$('openb').onclick=pick;$('pickx').onclick=()=>$('pick').style.display='none';
let poll=null;$('exp').onclick=async()=>{if($('exp').dataset.run){await post('/export',{cancel:true});return}await post('/export',{});$('exp').dataset.run=1;$('exp').textContent='Stop';$('bar').style.display='block';
  poll=setInterval(async()=>{const e=await j('/export');$('bar').firstChild.style.width=(e.total?100*e.done/e.total:0)+'%';$('msg').textContent=e.running?('Page '+e.done+' of '+e.total+(e.log&&e.log.length?' · '+e.log[e.log.length-1]:'')):(e.error||('Saved '+e.out));
    if(!e.running){clearInterval(poll);delete $('exp').dataset.run;$('exp').textContent='Export PDF';$('bar').style.display='none'}},700)};
load();
</script></body></html>"""


def main():
    if len(sys.argv) > 1:
        B.open(sys.argv[1])
    srv = None
    for port in range(PORT, PORT + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), H)
            break
        except OSError:
            continue
    if srv is None:
        sys.exit("No free port found")
    url = f"http://127.0.0.1:{port}/"
    print(f"Dewarp is running at {url}  (keep this window open; Ctrl+C to quit)")
    if not os.environ.get("DEWARP_NO_BROWSER"):
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
