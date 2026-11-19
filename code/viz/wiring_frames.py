"""Images for the wiring page: one real 1 cm frame of Scroll 1 (region 1) followed through the pipeline, for a good map and for the weak map.
Writes outputs/wiring/frames.json: {name: base64 JPEG}. Panels are 256 px."""
import sys, json, base64, numpy as np, torch, torch.nn.functional as F, cv2
from PIL import Image, ImageDraw, ImageFont
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/letters_truth"); sys.path.insert(0, f"{R}/code/scorer_loss"); sys.path.insert(0, f"{R}/code/scoring_eval/hw")
import letterseg as LS, dense_lib as DL, pages
y0, x0 = 1800, 400; net = LS.load("foldA"); font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26); out = {}
def enc(a, size=256):
    a = np.asarray(a); im = Image.fromarray(a).resize((size, size), Image.BILINEAR if a.shape[0] > size else Image.NEAREST) if not isinstance(a, Image.Image) else a
    import io; b = io.BytesIO(); im.convert("RGB").save(b, format="JPEG", quality=84); return base64.b64encode(b.getvalue()).decode()
g8 = lambda t: (np.clip(t, 0, 1) * 255).astype(np.uint8)
ct = np.load(f"{R}/outputs/scorer_loss/pilot/s1_ds4_16pl.npy", mmap_mode="r"); pl = np.asarray(ct[y0:y0 + 1024, x0:x0 + 1024, 8]).astype(np.float32); lo, hi = np.percentile(pl, [1, 99]); out["ct"] = enc(g8((pl - lo) / (hi - lo)))
tile = np.asarray(ct[y0 + 448:y0 + 576, x0 + 448:x0 + 576, 8]).astype(np.float32); out["ct_tile"] = enc(g8((tile - lo) / (hi - lo)), 128)
for name, P in (("good", DL.canon("r1")), ("weak", np.load(f"{R}/outputs/scorer_loss/wtl/P0_r1.npy").astype(np.float32))):
    fr = torch.from_numpy(np.ascontiguousarray(P[y0:y0 + 1024, x0:x0 + 1024])).cuda(); S = pages.soft_rank(F.interpolate(fr[None, None], size=192, mode="area")).view(1, 1, 192, 192)
    with torch.no_grad(): zi, zc, zh = net(S)
    ink = torch.sigmoid(zi)[0, 0].cpu().numpy(); pc = F.softmax(zc, 1)[0]; ctr = torch.sigmoid(zh)[0, 0]
    out[f"{name}_map"] = enc(g8(fr.cpu().numpy())); out[f"{name}_rank"] = enc(g8(S[0, 0].cpu().numpy())); out[f"{name}_ink"] = enc(g8(ink))
    # centres with the letter named at each peak
    hm = Image.fromarray(g8(ctr.cpu().numpy() * 0.8)).resize((256, 256), Image.BILINEAR).convert("RGB"); d = ImageDraw.Draw(hm)
    pk = (ctr == F.max_pool2d(ctr[None, None], 13, 1, 6)[0, 0]) & (ctr > 0.25); ys, xs = torch.nonzero(pk, as_tuple=True); w = F.avg_pool2d(torch.sigmoid(zi), 4)[0, 0]
    for cy, cx in zip(ys.tolist(), xs.tolist()):
        a, b, c, e = max(cy - 5, 0), cy + 6, max(cx - 5, 0), cx + 6; k = int((pc[:24, a:b, c:e] * w[a:b, c:e]).sum((1, 2)).argmax()); X, Y = cx * 256 / 48, cy * 256 / 48
        d.ellipse([X - 4, Y - 4, X + 4, Y + 4], fill=(255, 138, 31)); d.text((X + 6, Y - 30), LS.LET[k], fill=(255, 138, 31), font=font)
    out[f"{name}_ctr"] = enc(hm); print(name, "peaks", len(ys), "mean ink", float(ink.mean()))
json.dump(out, open(f"{R}/outputs/wiring/frames.json", "w")); print({k: len(v) for k, v in out.items()})
