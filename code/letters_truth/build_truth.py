"""Second-pass annotations (outputs/letters_truth/rK_v2.json: one box per letter of the published edition, column 2) -> truth.json.
Each entry: reg, box, ed (letter), ed_status (r read / u unclear / s supplied in the edition), seen (clear / partial / none on the standard map), line, idx."""
import sys, json, glob, os
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/letters_truth"); import dclp
R = "/home/lucaswiman/personal/scrollprize/outputs/letters_truth"; ED = {int(e["line"]): e for e in dclp.lines() if e["col"] == "2" and e["text"].strip("_")}
out = []; bad = 0
for f in sorted(glob.glob(f"{R}/r[0-9]_v2.json")):
    reg = os.path.basename(f)[:2]; n = dict(clear=0, partial=0, none=0)
    for l in json.load(open(f)):
        e = ED.get(int(l["line"])); ok = e is not None and 0 <= int(l["idx"]) < len(e["text"]) and e["text"][int(l["idx"])] == l["ch"]
        if not ok: bad += 1; print("  mismatch with the edition:", reg, l); continue
        out.append(dict(reg=reg, x0=int(l["x0"]), y0=int(l["y0"]), x1=int(l["x1"]), y1=int(l["y1"]), ed=l["ch"], ed_status=e["status"][int(l["idx"])], seen=l.get("seen", "clear"), line=int(l["line"]), idx=int(l["idx"]))); n[out[-1]["seen"]] += 1
    print(reg, n)
json.dump(out, open(f"{R}/truth.json", "w"), ensure_ascii=False, indent=0); print(len(out), "letters;", bad, "entries dropped")
