"""Positive control for section 34 (2026-11-20): can letter tracing bring back letters that are known to be in the CT but that the model
under-detects? The model is argus-v3 with a handicap: seeded Gaussian noise on the 35k weights the adaptation trains (depth fusion +
norms; per tensor, noise std = SCALE x the tensor's own std), so the undamaged weights are reachable by the adaptation and the original
argus map is the answer key.
  sections        two non-overlapping 3 x 3 cm sections of wrap w058 holding the most frames where argus finds letters (score >= 0.10,
                  outputs/scorer_loss/unread_scan.jsonl) -> outputs/scorer_loss/pilot_p1, pilot_p2 (s1_ds4_16pl.npy; ref.npy = the original
                  argus map, used only by the ceiling arm and for judging) and pilot_p1r, pilot_p2r (depth reversed: null arm)
  calib S [S ...] handicap at each scale: map of p1 against the original map (1 cm frames, stride 256): letter score (LetterSeg fold B),
                  stroke agreement (correlation after removing scales > sigma 40 px), ink share -> outputs/scorer_loss/posctl/calib.txt
  write S         save the handicapped full checkpoint -> outputs/scorer_loss/posctl/handicap.pt (+ handicap.json)
usage: argus_posctl_prep.py sections | calib S [S ...] | write S"""
import sys, os, json, numpy as np
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"; W = f"{R}/data/pherc1447_w058"; O = f"{S}/posctl"; os.makedirs(O, exist_ok=True); mode = sys.argv[1]
if mode == "sections":
    for l in open(f"{S}/unread_scan.jsonl"):
        d = json.loads(l)
        if d["seg"] == "pherc1447_w058" and d["model"] == "argus" and d["frames"] > 500: row = d   # latest run wins
    pos = np.array(row["frame_pos"]); hit = np.array(row["per_frame"]) >= 0.10; cj = json.load(open(f"{W}/maps/crop.json")); (oy, ox), (H, Wd) = cj["origin"], cj["shape"]
    ct = np.load(f"{W}/ct96.npy", mmap_mode="r"); M = np.load(f"{W}/maps/argus.npy", mmap_mode="r")
    cand = []
    for y in range(0, H - 3071, 128):
        for x in range(0, Wd - 3071, 128):
            ins = (pos[:, 0] >= y) & (pos[:, 0] + 1024 <= y + 3072) & (pos[:, 1] >= x) & (pos[:, 1] + 1024 <= x + 3072); cand.append((int(hit[ins].sum()), int(ins.sum()), y, x))
    a, b = max(((a, b) for a in cand for b in cand if b[3] >= a[3] + 3072 or b[2] >= a[2] + 3072), key=lambda ab: (ab[0][0] + ab[1][0], ab[0][0]))
    for k, (n, nf, y, x) in enumerate(sorted((a, b), reverse=True), 1):   # map coordinates; ct96 = map + origin
        sec = np.zeros((3072, 3072, 16), np.uint8); sub = np.asarray(ct[oy + y:oy + y + 3072, ox + x:ox + x + 3072]); sec[:sub.shape[0], :sub.shape[1]] = sub
        ref = np.asarray(M[y:y + 3072, x:x + 3072]).astype(np.float16)
        for suf, arr in (("", sec), ("r", np.ascontiguousarray(sec[:, :, ::-1]))):
            d = f"{S}/pilot_p{k}{suf}"; os.makedirs(d, exist_ok=True); np.save(f"{d}/s1_ds4_16pl.npy", arr); np.save(f"{d}/ref.npy", ref)
            open(f"{d}/SOURCE.txt", "w").write(f"PHerc1447 wrap w058, map rows {y}:{y + 3072}, cols {x}:{x + 3072} (ct96.npy = map + {oy},{ox}); {n} of {nf} frames inside have argus letter score >= 0.10" + (" ; DEPTH ORDER REVERSED (null arm)" if suf else "") + ". ref.npy = original argus-v3 map (answer key, not a label). Positive control, section 34.\n")
        print(f"p{k}: map rows {y}:{y + 3072} cols {x}:{x + 3072}: {n} of {nf} frames with argus letters", flush=True)
    sys.exit()
import torch, torch.nn.functional as F, cv2
for p in ("code/scorer_loss", "code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
os.environ["A2_CKPT"] = f"{R}/models/argus-v3/argus-v3.pth"
import a2_common as AC, letterseg as LSM, pages as PG
model, tp = AC.load_model(train=False); p0 = {n: p.detach().clone() for n, p in tp}; g = torch.Generator(device="cpu"); g.manual_seed(0)
noise = {n: (torch.randn(p.shape, generator=g) * (float(p.std()) if p.numel() > 1 else float(p.abs()))).cuda() for n, p in tp}
def setw(s):
    for n, p in tp: p.data.copy_(p0[n] + s * noise[n])
if mode == "write":
    s = float(sys.argv[2]); setw(s); torch.save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()}), f"{O}/handicap.pt")
    json.dump(dict(scale=s, seed=0, tensors=len(tp), weights=sum(p.numel() for _, p in tp), note="argus-v3 + noise on depth_fusion.* and *.norm.* (std = scale x tensor std)"), open(f"{O}/handicap.json", "w")); print("wrote", f"{O}/handicap.pt", "scale", s); sys.exit()
net = LSM.load("foldB"); ct = np.load(f"{S}/pilot_p1/s1_ds4_16pl.npy"); v = AC.to_vol(ct); ne = ct.max(-1) > 0
frames = [(y, x) for y in range(0, 2049, 256) for x in range(0, 2049, 256) if ne[y:y + 1024, x:x + 1024].mean() >= 0.9]
def shuf(P, gg):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); B = B[torch.randperm(64, generator=gg, device=P.device)]; return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def score(M):
    T = torch.from_numpy(M).cuda(); gg = torch.Generator(device="cuda"); gg.manual_seed(0); pr = lambda Q: float(torch.sigmoid(net(PG.soft_rank(F.adaptive_avg_pool2d(Q[None, None], 192)).view(1, 1, 192, 192))[2].float())[0, 0].flatten().topk(40).values.mean())
    return np.array([pr(T[y:y + 1024, x:x + 1024]) - pr(shuf(T[y:y + 1024, x:x + 1024], gg)) for y, x in frames])
hp = lambda M: M - cv2.GaussianBlur(M, (0, 0), 40)
M0 = AC.full_map(model, v).astype(np.float32); c0 = score(M0); h0 = hp(M0); let = c0 >= 0.10; L = [f"p1: {len(frames)} frames, {int(let.sum())} with original letter score >= 0.10 (fold B). Columns over those frames / over all frames.", "scale | letter score (letters / all) | agreement with original (letters / all) | ink share"]
L.append(f"0 (original) | {c0[let].mean():+.3f} / {c0.mean():+.3f} | 1 / 1 | {(M0[ne] > 0.5).mean():.3f}")
for s in map(float, sys.argv[2:]):
    setw(s); M = AC.full_map(model, v).astype(np.float32); c = score(M); h = hp(M); ag = np.array([np.corrcoef(h[y:y + 1024:2, x:x + 1024:2].ravel(), h0[y:y + 1024:2, x:x + 1024:2].ravel())[0, 1] for y, x in frames])
    L.append(f"{s:g} | {c[let].mean():+.3f} / {c.mean():+.3f} | {np.nanmean(ag[let]):.3f} / {np.nanmean(ag):.3f} | {(M[ne] > 0.5).mean():.3f}"); print(L[-1], flush=True)
open(f"{O}/calib.txt", "a").write("\n".join(L) + "\n\n"); print("\n".join(L))
