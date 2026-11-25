"""One command for the interactive overnight viewer (PHerc. 1447 w058/w060 ink overlays, LetterSeg letters, surface mesh).

    .venv/bin/python -I code/viz/overnight_viewer.py               # export maps + LetterSeg letters (GPU, ~2 min), build the page
    .venv/bin/python -I code/viz/overnight_viewer.py --build-only  # rebuild index.html from existing exports (CPU, seconds)
    .venv/bin/python -I code/viz/overnight_viewer.py --serve       # ... then serve it at http://localhost:8765/

Steps: export_overnight_viewer.py (CT layers, labels, every overlay in overnight_registry.OVERLAYS, AP/AUC, tifxyz mesh)
-> export_overnight_letters.py (LetterSeg class map, centres and names for each overlay_registry.LETTER_RUNS entry)
-> build_overnight_viewer.py (inlines data into overnight_viewer.tmpl.html).
Output: outputs/viz/overnight_viewer/ (index.html + w058/ w060/ images; git-ignored, derived from CC BY-NC data).
Open it over HTTP, not file:// (WebGL refuses images from a file:// page).
Inputs it needs: data/pherc1447_ymn_{w058,w060}, data/pherc1447_labels, data/pherc1447_mesh, models/argus-v3 stored maps,
outputs/foundation/locked_eval/cache/*.npz, outputs/foundation/greek_prior_ink/*_prob.npy, outputs/letterseg/fold{A,B}.pt.
"""

import argparse
import functools
import http.server
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/viz"))
OUT = ROOT / "outputs/viz/overnight_viewer"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build-only", action="store_true", help="skip the GPU exports; rebuild index.html from existing data.json / letters.json")
    ap.add_argument("--letters-only", action="store_true", help="re-run only the LetterSeg letter export, then build")
    ap.add_argument("--serve", action="store_true", help="serve the result over HTTP when done")
    ap.add_argument("--host", default="127.0.0.1", help="bind address for --serve (use 0.0.0.0 for LAN/Tailscale)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    if not a.build_only:
        if not a.letters_only:
            import export_overnight_viewer
            export_overnight_viewer.main()
        import export_overnight_letters
        export_overnight_letters.main()
    import build_overnight_viewer
    build_overnight_viewer.main()

    if a.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(OUT))
        with http.server.ThreadingHTTPServer((a.host, a.port), handler) as srv:
            shown = "localhost" if a.host in ("127.0.0.1", "0.0.0.0", "") else a.host
            print(f"serving {OUT} on {a.host}:{a.port} (http://{shown}:{a.port}/)  (Ctrl-C to stop)", flush=True)
            srv.serve_forever()


if __name__ == "__main__":
    main()
