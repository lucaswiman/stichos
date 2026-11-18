"""Blind 0-3 "handwriting-ness" rater for the handwriting-score frames.

Serves tiles from outputs/labeler/tiles/NNN.png one at a time and saves ratings to
outputs/labeler/ratings.json (and ratings.csv). The answer key is never served.
Run: python server.py [port]
"""
import json, os, re, sys, tempfile, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = os.environ.get("LABELER_ROOT", "/home/lucaswiman/personal/scrollprize/outputs/labeler")
TILES = os.environ.get("LABELER_TILES", os.path.join(ROOT, "tiles"))
RATINGS = os.path.join(ROOT, "ratings.json")
IDS = sorted(int(f[:3]) for f in os.listdir(TILES) if re.fullmatch(r"\d{3}\.png", f))
LOCK = threading.Lock()


def load():
    try:
        with open(RATINGS) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save(r):
    fd, tmp = tempfile.mkstemp(dir=ROOT)
    with os.fdopen(fd, "w") as f:
        json.dump(r, f, indent=1, sort_keys=True)
    os.replace(tmp, RATINGS)
    with open(os.path.join(ROOT, "ratings.csv"), "w") as f:
        f.write("tile,rating_0to3,time\n")
        for k in sorted(r):
            f.write(f"{k},{r[k]['rating']},{r[k]['time']}\n")


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="theme-color" content="#16181c">
<title>Scroll frame rater</title>
<style>
:root{--bg:#16181c;--fg:#e8e8e8;--mut:#9aa0a6;--acc:#f2c14e;--btn:#2a2e35;color-scheme:dark}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--fg);font:15px -apple-system,system-ui,sans-serif;-webkit-text-size-adjust:100%}
main{max-width:680px;margin:auto;padding:max(8px,env(safe-area-inset-top)) max(12px,env(safe-area-inset-right)) max(10px,env(safe-area-inset-bottom)) max(12px,env(safe-area-inset-left));
 min-height:100dvh;display:flex;flex-direction:column;gap:6px}
h1{font-size:16px;margin:0}.mut{color:var(--mut);font-size:12px;line-height:1.35}
#top{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
#bar{height:5px;background:#333;border-radius:3px;overflow:hidden;flex:none}#fill{height:100%;background:var(--acc);width:0;transition:width .2s}
/* image fills the space left after header and buttons, square, never wider than the screen */
#wrap{flex:1 1 auto;display:flex;align-items:center;justify-content:center;min-height:0}
#img{display:block;aspect-ratio:__ASPECT__;background:#000;width:min(100%,calc((100dvh - 215px) * __ASPECT__),__MAXW__px);height:auto;border-radius:4px;touch-action:pan-y pinch-zoom}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;flex:none}
.nav3{display:grid;grid-template-columns:1fr 1fr 1.3fr;gap:6px;flex:none}
button{-webkit-appearance:none;appearance:none;background:var(--btn);color:var(--fg);border:1px solid #444;border-radius:10px;
 min-height:48px;padding:6px 4px;font-size:14px;line-height:1.15;cursor:pointer;touch-action:manipulation;-webkit-tap-highlight-color:transparent;user-select:none;-webkit-user-select:none}
.grid button b{display:block;font-size:20px}
.grid button span{font-size:11px;color:var(--mut)}
button.sel{border-color:var(--acc);box-shadow:0 0 0 2px var(--acc) inset}
button:active{filter:brightness(1.3)}
.nav3 button{min-height:40px;font-size:13px}
kbd{background:#333;border-radius:4px;padding:1px 5px;font-size:11px}
details{color:var(--mut);font-size:12px;flex:none}details p{margin:4px 0}
.kb{display:none}@media (hover:hover) and (pointer:fine){.kb{display:inline}}
@media (min-width:600px){h1{font-size:18px}.mut{font-size:13px}}
</style></head><body><main>
<div id="top"><h1>__TITLE__</h1><span class="mut" id="count"></span></div>
<div id="bar"><div id="fill"></div></div>
<div class="mut" id="status"></div>
<div id="wrap"><img id="img" alt="frame"></div>
<div class="grid" id="rate"></div>
<div class="nav3"><button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button><button id="unr">Next unrated</button></div>
<details><summary>What am I looking at?</summary>
<p>A __SIZE__ window of an ink-prediction map from a Herculaneum scroll; white = predicted ink. __CTRL__ Rate what you see.</p>
<p>__RUBRIC__</p>
<p>Swipe left/right on the image to move; pinch to zoom.<span class="kb"> Keys: <kbd>0</kbd>&ndash;<kbd>3</kbd> rate, <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> move, <kbd>u</kbd> next unrated.</span></p></details>
</main><script>
const IDS=__IDS__;let R={},i=0;
const L=__LABELS__;
const rate=document.getElementById('rate');
L.forEach(([n,t],k)=>{const b=document.createElement('button');b.innerHTML=`<b>${n}</b><span>${t}</span>`;b.onclick=()=>setR(k);rate.appendChild(b)});
let tx=null,ty=null;const im=document.getElementById('img');
im.addEventListener('touchstart',e=>{if(e.touches.length==1){tx=e.touches[0].clientX;ty=e.touches[0].clientY}else tx=null},{passive:true});
im.addEventListener('touchend',e=>{if(tx===null)return;const t=e.changedTouches[0],dx=t.clientX-tx,dy=t.clientY-ty;tx=null;
 if(Math.abs(dx)>50&&Math.abs(dx)>2*Math.abs(dy)){(dx<0?document.getElementById('next'):document.getElementById('prev')).click()}},{passive:true});
async function init(){R=await (await fetch('ratings')).json();const u=IDS.findIndex(x=>!(pad(x) in R));i=u<0?0:u;show()}
const pad=x=>String(x).padStart(3,'0');
function show(){const id=pad(IDS[i]);document.getElementById('img').src='tile/'+id+'.png';
const n=Object.keys(R).length;document.getElementById('fill').style.width=(100*n/IDS.length)+'%';
document.getElementById('count').textContent=`rated ${n}/${IDS.length}`;
document.getElementById('status').textContent=`Frame ${i+1} of ${IDS.length} (#${id})`+(n==IDS.length?' · all done, thank you!':'');
[...rate.children].forEach((b,k)=>b.classList.toggle('sel',!!(R[id]&&R[id].rating===k)));
const nx=new Image();if(i+1<IDS.length)nx.src='tile/'+pad(IDS[i+1])+'.png'}
async function setR(k){const id=pad(IDS[i]);R[id]={rating:k};
const r=await fetch('rate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tile:id,rating:k})});
if(!r.ok){alert('save failed');return}R=await r.json();if(i+1<IDS.length)i++;show()}
function nextUnrated(){for(let d=1;d<=IDS.length;d++){const j=(i+d)%IDS.length;if(!(pad(IDS[j]) in R)){i=j;break}}show()}
document.getElementById('prev').onclick=()=>{if(i>0)i--;show()};
document.getElementById('next').onclick=()=>{if(i+1<IDS.length)i++;show()};
document.getElementById('unr').onclick=nextUnrated;
document.addEventListener('keydown',e=>{if(e.key>='0'&&e.key<='3')setR(+e.key);else if(e.key=='ArrowLeft')document.getElementById('prev').click();
else if(e.key=='ArrowRight')document.getElementById('next').click();else if(e.key=='u')nextUnrated()});
init();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if not ctype.startswith("image") else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            E = os.environ.get
            page = (PAGE.replace("__LABELS__", E("LABELER_LABELS", '[["0","nothing"],["1","strokes"],["2","letter-like"],["3","legible"]]'))
                    .replace("__ASPECT__", E("LABELER_ASPECT", "1")).replace("__MAXW__", E("LABELER_MAXW", "640"))
                    .replace("__TITLE__", E("LABELER_TITLE", "Handwriting in this frame?"))
                    .replace("__RUBRIC__", E("LABELER_RUBRIC", "<b>0</b> nothing: noise, blank, random blobs &middot; <b>1</b> stroke-like marks, no letters &middot; <b>2</b> some letter-like shapes or hint of lines &middot; <b>3</b> legible letters.")))
            return self._send(200, page.replace("__CTRL__", os.environ.get("LABELER_CTRL", "Some frames are scrambled controls.")).replace("__IDS__", json.dumps(IDS)).replace("__SIZE__", os.environ.get("LABELER_SIZE", "20&times;20&nbsp;mm (4&nbsp;cm&sup2;)")).encode(), "text/html; charset=utf-8")
        if p == "/ratings":
            with LOCK:
                return self._send(200, json.dumps(load()).encode(), "application/json")
        m = re.fullmatch(r"/tile/(\d{3})\.png", p)
        if m and int(m.group(1)) in IDS:
            with open(os.path.join(TILES, m.group(1) + ".png"), "rb") as f:
                return self._send(200, f.read(), "image/png")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/rate":
            return self._send(404, b"not found", "text/plain")
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            tile, rating = str(d["tile"]), int(d["rating"])
            assert re.fullmatch(r"\d{3}", tile) and int(tile) in IDS and 0 <= rating <= 3
        except Exception:
            return self._send(400, b"bad request", "text/plain")
        with LOCK:
            r = load()
            r[tile] = {"rating": rating, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            save(r)
        self._send(200, json.dumps(r).encode(), "application/json")

    def log_message(self, fmt, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"serving {len(IDS)} tiles on 0.0.0.0:{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
