"""Print the tables in outputs/viz/overnight_viewer_findings.md from the viewer exports (CPU, seconds).

Reads outputs/viz/overnight_viewer/data.json (AP/AUC per overlay) and letters.json (LetterSeg centres and names), both written by
code/viz/overnight_viewer.py, plus Neon's outputs/foundation/h2_causality_controls/h2_causality_results.json.
usage: .venv/bin/python -I code/viz/overnight_findings_tables.py
"""

import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/viz"))
from overnight_registry import LETTER_RUNS, OVERLAYS  # noqa: E402

OUT = ROOT / "outputs/viz/overnight_viewer"
WS = ("w058", "w060")
THR = 0.2  # minimum centre strength for a named letter


def main():
    d = json.loads((OUT / "data.json").read_text())
    L = json.loads((OUT / "letters.json").read_text())
    h2 = json.loads((ROOT / "outputs/foundation/h2_causality_controls/h2_causality_results.json").read_text())
    C = L["classes"]

    print("## Overlays on the locked pixels (AP / AUC)\n")
    print(f"Ink prevalence: w058 {d['windings']['w058']['ink_prevalence']:.3f}, w060 {d['windings']['w060']['ink_prevalence']:.3f}\n")
    print("| Overlay | Group | w058 AP | w058 AUC | w060 AP | w060 AUC |\n|---|---|---|---|---|---|")
    for o in OVERLAYS:
        m = [d["windings"][w]["metrics"][o["id"]] for w in WS]
        print(f"| {o['label']} | {o['group']} | {m[0]['ap']:.3f} | {m[0]['auc']:.3f} | {m[1]['ap']:.3f} | {m[1]['auc']:.3f} |")

    print("\n## Neon's H2 controls, w060 (AP; from h2_causality_results.json)\n")
    print("| Model | raw | best generic smoothing | upright, best of pure / 50% blend | upright minus best generic | sideways (pure, mean of 90/270) |\n|---|---|---|---|---|---|")
    for mname, v in h2["models"].items():
        e = v["PHerc1447_w060"]
        s = e["summary"]
        up = max(s["upright_pure_ap"], s["upright_b50_ap"])
        sp = e["best_generic_spatial"]["ap"]
        print(f"| {mname} | {e['base']['ap']:.3f} | {sp:.3f} | {up:.3f} | {up - sp:+.3f} | {s['sideways_pure_ap']:.3f} |")

    print(f"\n## LetterSeg letters in the labelled area (centre >= {THR})\n")
    print("ink = mean ground-truth ink share in the 2.5 mm box around each centre; share = the named letter's share of class x ink mass "
          "in the 41-cell window (1/24 = 0.042 if spread evenly)\n")
    print("| LetterSeg run | Winding | n | ink | median share | median runner-up share | most frequent names |\n|---|---|---|---|---|---|---|")
    for r in LETTER_RUNS:
        for w in WS:
            pk = [p for p in L["windings"][w][r["id"]]["peaks"] if p[7] >= 0.5 and p[3] >= THR]
            if not pk:
                print(f"| {r['label']} | {w} | 0 | – | – | – | – |")
                continue
            ink = statistics.mean(p[8] for p in pk)
            sh = statistics.median(p[4] for p in pk)
            s2 = statistics.median(p[6] for p in pk)
            top = ", ".join(f"{c} {k}" for c, k in collections.Counter(C[p[2]] for p in pk).most_common(3))
            print(f"| {r['label']} | {w} | {len(pk)} | {ink:.3f} | {sh:.2f} | {s2:.2f} | {top} |")


if __name__ == "__main__":
    main()
