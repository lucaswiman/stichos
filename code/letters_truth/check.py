"""Draw an annotation file back onto the map so the annotator can check box placement. usage: check.py REGION OUT.png [ANNOTATION_NAME]
ANNOTATION_NAME defaults to REGION (reads outputs/letters_truth/<name>.json)."""
import sys, json, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize/outputs/letters_truth"
reg, out = sys.argv[1], sys.argv[2]
im = cv2.cvtColor(cv2.imread(f"{R}/img/{reg}_canon.png", 0), cv2.COLOR_GRAY2BGR); L = json.load(open(f"{R}/{sys.argv[3] if len(sys.argv) > 3 else reg}.json"))
for i, l in enumerate(L):
    col = {"high": (0, 255, 0), "med": (0, 200, 255), "low": (0, 0, 255), "clear": (0, 255, 0), "partial": (0, 200, 255), "none": (0, 0, 255)}.get(l.get("seen", l.get("conf")), (255, 0, 255))
    cv2.rectangle(im, (int(l["x0"]), int(l["y0"])), (int(l["x1"]), int(l["y1"])), col, 6)
    cv2.putText(im, f"{i}", (int(l["x0"]) + 8, int(l["y0"]) + 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, col, 5, cv2.LINE_AA)
cv2.imwrite(out, cv2.resize(im, (1536, 1536), interpolation=cv2.INTER_AREA)); print("wrote", out, len(L), "boxes; numbers are list indices; green high, orange med, red low")
