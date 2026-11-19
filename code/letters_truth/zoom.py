"""Gridded zoom for letter annotation. usage: zoom.py REGION X0 Y0 SIZE OUT.png
Cuts the SIZE x SIZE px square with top-left corner (X0, Y0) out of the standard model's ink map of REGION (3072 x 3072 px, 9.6 um per px),
shows it at 1024 px with a faint grid every 128 map px and map coordinates written along the top and left edges every 256 px."""
import sys, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize/outputs/letters_truth"
reg, x0, y0, size, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
im = cv2.imread(f"{R}/img/{reg}_canon.png", 0); H, W = im.shape
x0 = max(0, min(x0, W - size)); y0 = max(0, min(y0, H - size)); D = 1024; s = D / size
c = cv2.cvtColor(cv2.resize(im[y0:y0 + size, x0:x0 + size], (D, D), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
pad = 44; canvas = np.full((D + pad, D + pad, 3), 30, np.uint8); canvas[pad:, pad:] = c
for v in range((x0 // 128) * 128, x0 + size + 1, 128):
    if v < x0: continue
    p = int(round((v - x0) * s)) + pad; major = v % 256 == 0
    cv2.line(canvas, (p, pad), (p, D + pad - 1), (0, 200, 255) if major else (0, 110, 150), 1)
    if major: cv2.putText(canvas, str(v), (p - 16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
for v in range((y0 // 128) * 128, y0 + size + 1, 128):
    if v < y0: continue
    p = int(round((v - y0) * s)) + pad; major = v % 256 == 0
    cv2.line(canvas, (pad, p), (D + pad - 1, p), (0, 200, 255) if major else (0, 110, 150), 1)
    if major: cv2.putText(canvas, str(v), (2, p + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)
cv2.imwrite(out, canvas); print(f"wrote {out}: map x {x0}..{x0 + size}, y {y0}..{y0 + size}")
