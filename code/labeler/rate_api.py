"""Blind-rate tile sets with an OpenAI vision model (one tile per request, no prompt caching).

Usage: python rate_api.py MODEL SET   (SET = set1 | limegs)
Writes outputs/api_labels/<model>/ratings_<set>.csv and a usage ledger; hard spend cap per run.
"""
import base64, csv, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI, RateLimitError, APIError, APIConnectionError, APITimeoutError

PRICES = {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.00, 5.00)}  # $/1M in, out (OpenAI pricing page)
CAP_USD = 8.0
O = "/home/lucaswiman/personal/scrollprize/outputs"
SETS = {
    "set1": (f"{O}/labeler/tiles", 104, "Each tile covers 20x20 mm; letters are about 3-4 mm tall (about 5-6 letters per line, 2-3 lines). "
             "Some tiles may be synthetic scrambled controls (shuffled patches, phase-randomized noise, random blobs)."),
    "limegs": (f"{O}/hs_v2/limegs_blind/tiles", 150, "Each tile covers about 10x10 mm; letters are about 3-4 mm tall, so roughly 2-3 letters and about one line per tile."),
}
PROMPT = """You are rating one image tile from a Herculaneum papyrus scroll research project.
The tile is a window of an ML ink-prediction map of a carbonized papyrus; white = predicted ink, black = no ink.
The script is Greek majuscule bookhand: capital letters, lunate sigma (C-shaped), no word spaces. {scale}

Rate the tile with exactly this rubric:
0 = nothing (noise, blank, random blobs)
1 = stroke-like marks but no letters
2 = some letter-like shapes or a hint of text lines
3 = legible: at least one clearly identifiable character

Also give: n_letters (count of clearly identifiable letters), letters (your best reading, '?' for doubtful), synthetic (whether this looks like a synthetic scrambled control: yes/no/unsure), and a one-line note."""
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["rating", "n_letters", "letters", "synthetic", "note"],
          "properties": {"rating": {"type": "integer", "enum": [0, 1, 2, 3]}, "n_letters": {"type": "integer"},
                         "letters": {"type": "string"}, "synthetic": {"type": "string", "enum": ["yes", "no", "unsure"]},
                         "note": {"type": "string"}}}

model, setname = sys.argv[1], sys.argv[2]
tiles_dir, n, scale = SETS[setname]
pin, pout = (p / 1e6 for p in PRICES[model])
out_dir = Path(f"{O}/api_labels/{model}"); out_dir.mkdir(parents=True, exist_ok=True)
ledger = out_dir / "usage.jsonl"; out_csv = out_dir / f"ratings_{setname}.csv"
client = OpenAI(api_key=Path(os.path.expanduser("~/.secrets/OPENAI_API_KEY")).read_text().strip(), max_retries=0, timeout=180)
lock = threading.Lock(); spent = [sum(json.loads(l)["usd"] for l in ledger.read_text().splitlines()) if ledger.exists() else 0.0]


def rate(t):
    if spent[0] > CAP_USD:
        raise RuntimeError("spend cap reached")
    b64 = base64.b64encode(open(f"{tiles_dir}/{t:03d}.png", "rb").read()).decode()
    kw = dict(model=model, store=False, max_output_tokens=4000, prompt_cache_options={"mode": "explicit"},
              input=[{"role": "user", "content": [{"type": "input_text", "text": PROMPT.format(scale=scale)},
                                                  {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}]}],
              text={"format": {"type": "json_schema", "name": "rating", "strict": True, "schema": SCHEMA}})
    for a in range(8):
        try:
            r = client.responses.create(**kw); break
        except (RateLimitError, APIConnectionError, APITimeoutError):
            time.sleep(min(60, 2 ** a + 1))
        except APIError as e:
            if getattr(e, "status_code", 0) and e.status_code >= 500:
                time.sleep(min(60, 2 ** a + 1)); continue
            raise
    else:
        raise RuntimeError("retries exhausted")
    u = r.usage; det = getattr(u, "input_tokens_details", None)
    cached = getattr(det, "cached_tokens", 0) if det else 0
    cw = getattr(det, "cache_write_tokens", 0) if det else 0
    usd = u.input_tokens * pin + u.output_tokens * pout
    with lock:
        spent[0] += usd
        ledger.open("a").write(json.dumps(dict(set=setname, tile=t, input=u.input_tokens, output=u.output_tokens,
                                                cached=cached, cache_write=cw, usd=usd)) + "\n")
    if cached or cw:
        raise RuntimeError(f"caching active on tile {t}: cached={cached} write={cw}")
    return t, json.loads(r.output_text)


with ThreadPoolExecutor(8) as ex:
    res = dict(ex.map(rate, range(n)))
with out_csv.open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["tile", "rating", "n_letters", "letters", "synthetic", "note"])
    for t in range(n):
        d = res[t]; w.writerow([t, d["rating"], d["n_letters"], d["letters"], d["synthetic"], d["note"]])
print(f"{model} {setname}: {n} tiles, run total spend so far ${spent[0]:.3f}")
