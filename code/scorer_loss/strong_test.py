"""Does the label-free loop improve a STRONG model on a scroll it never saw? (2026-11-20) Truth-checked on the held-out 1 cm frames with hand
labels of PHerc 0841 / 0009B / 0814 (outputs/scoring_eval/L3/frames.json, 16 per scroll). Start = any HybridInk checkpoint (e.g. argus-v3,
which never used PHerc0841; the official ink9um model, trained on 0139/0814/1667/Paris4).
Recipe = the best one from Scroll 1: train only on the half of the frames the starting map rates densest (share of pixels > 0.5; label-free),
LetterSeg traces the current map, traced ink kept only where the map is >= 0.5, traced background <= 0.1, 35k weights (first layer + norms),
Adam 1e-3; checkpoints every 25 steps; the checkpoint (or the start) with the highest arrangement contrast over all 16 frames is the pick.
Reports hand-label AP on the frames NOT trained on (and on all) for the start, every checkpoint and the pick.
usage: strong_test.py SCROLL CKPT NAME [SEED=0] [STEPS=100]   -> outputs/scorer_loss/strong_test.jsonl"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/llm_labels", "code/scoring_eval", "code/scorer_loss", "code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import teacher_model, l3_train, letterseg as LSM, pages as PG
from sklearn.metrics import average_precision_score
BG = float(os.environ.get("ST_BG", "1.0"))   # ST_BG=0.3: background labels only where the map ALSO says background (labels only where model and letter model agree)
X, ckpt, name = sys.argv[1], sys.argv[2], sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0; steps = int(sys.argv[5]) if len(sys.argv) > 5 else 100
O = f"{R}/outputs/scoring_eval/L3"; fr = json.load(open(f"{O}/frames.json")); key = lambda q: "0814" if "814" in q else "0841" if "841" in q else "0009B"; idx = [i for i, f in enumerate(fr) if key(f["seg"]) == X]
CT = torch.from_numpy(np.load(f"{O}/frame_ct.npy", mmap_mode="r")[idx]).cuda(); LAB = torch.from_numpy(np.load(f"{O}/frame_lab.npy", mmap_mode="r")[idx]).cuda(); FWD = list(range(16)) + [15]; n = len(idx)
torch.manual_seed(seed); rng = np.random.default_rng(seed); gen = torch.Generator(device="cuda"); gen.manual_seed(seed)
model = teacher_model.HybridInk(); model.load_state_dict({k: v.float() for k, v in torch.load(ckpt, map_location="cpu", weights_only=True)["model"].items()}); model = model.cuda().eval(); tp = []
for n_, p in model.named_parameters():
    ok = n_.startswith("depth_fusion.") or ".norm." in n_; p.requires_grad_(ok)
    if ok: tp.append(p)
LSN = LSM.load("foldA"); [p.requires_grad_(False) for p in LSN.parameters()]; w = np.hanning(130)[1:-1]; HW = torch.from_numpy(np.outer(w, w).astype(np.float32)).cuda()
vol = lambda i: CT[i][:, :, FWD].permute(2, 0, 1)
def tiles(v, pos, grad):
    out = []
    for s in range(0, len(pos), 81):
        x = teacher_model.robust_mad(torch.stack([v[:, a:a + 128, b:b + 128] for a, b in pos[s:s + 81]]).float()[:, None])
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16): out.append(model(x)[:, 0].float())
    return torch.cat(out)
@torch.no_grad()
def predict(i):
    v = vol(i); pos = [(a, b) for a in range(0, 1025, 64) for b in range(0, 1025, 64)]; z = tiles(v, pos, False).sigmoid(); acc = torch.zeros(1152, 1152, device="cuda"); ws = torch.zeros(1152, 1152, device="cuda")
    for (a, b), p in zip(pos, z): acc[a:a + 128, b:b + 128] += p * HW; ws[a:a + 128, b:b + 128] += HW
    return (acc / ws.clamp_min(1e-6))[64:1088, 64:1088]
P9 = [(a, b) for a in range(0, 1152, 128) for b in range(0, 1152, 128)]
def frame_logits(i, k, fl):
    v = vol(i); v = v.flip(2) if fl else v; v = torch.rot90(v, k, (1, 2)); z = tiles(v, P9, True).view(9, 9, 128, 128).permute(0, 2, 1, 3).reshape(1152, 1152); z = torch.rot90(z, -k, (0, 1)); z = z.flip(1) if fl else z; return z[64:1088, 64:1088]
@torch.no_grad()
def ls(P): zi, zc, zh = LSN(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return F.interpolate(torch.sigmoid(zi.float()), size=1024, mode="bilinear", align_corners=False)[0, 0], torch.sigmoid(zh.float())[0, 0]
@torch.no_grad()
def contrast(Ps):
    g = torch.Generator(device="cuda"); g.manual_seed(0); out = []
    for P in Ps:
        c = float(ls(P)[1].flatten().topk(40).values.mean()); B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128)
        out.append(c - np.mean([float(ls(B[torch.randperm(64, generator=g, device="cuda")].view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024))[1].flatten().topk(40).values.mean()) for _ in range(4)]))
    return float(np.mean(out))
def ap_of(Ps, sel):
    ps = torch.cat([Ps[i][::2, ::2][LAB[i][::2, ::2] > 0] for i in sel]).cpu().numpy(); ys = torch.cat([(LAB[i][::2, ::2] == 2)[LAB[i][::2, ::2] > 0] for i in sel]).cpu().numpy(); return float(average_precision_score(ys, ps))
P0 = [predict(i) for i in range(n)]; dens = np.array([float((P > 0.5).float().mean()) for P in P0]); order = np.argsort(-dens); train = [int(i) for i in order[:n // 2]]; test = [int(i) for i in order[n // 2:]]
with torch.no_grad():
    prec = lambda sel, andp: float(sum(int(((LAB[i] == 2) & (ls(P0[i])[0] >= 0.6) & (P0[i] >= andp)).sum()) for i in sel) / max(1, sum(int(((LAB[i] > 0) & (ls(P0[i])[0] >= 0.6) & (P0[i] >= andp)).sum()) for i in sel)))
    tp_all, tp_train, tp_train_and = prec(range(n), 0), prec(train, 0), prec(train, 0.5)
cands = [dict(step=0, contrast=contrast(P0), ap_test=ap_of(P0, test), ap_train=ap_of(P0, train), ap_all=ap_of(P0, range(n)))]
print(f"{X} from {name}: start hand-label AP all {cands[0]['ap_all']:.3f} (frames not trained on {cands[0]['ap_test']:.3f}, trained {cands[0]['ap_train']:.3f}) | contrast {cands[0]['contrast']:+.4f} | density of the 16 frames {dens.min():.3f}..{dens.max():.3f}"
      f" | traced ink that is real: all frames {tp_all:.2f}, dense half {tp_train:.2f}, dense half with P>=0.5 {tp_train_and:.2f}", flush=True)
opt = torch.optim.Adam(tp, lr=1e-3)
for step in range(1, steps + 1):
    i = int(train[rng.integers(len(train))]); k = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2)); z = frame_logits(i, k, fl); P = z.sigmoid().detach(); t = ls(P)[0]
    yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda"); yl[(t <= 0.1) & (P <= BG)] = 1; yl[(t >= 0.6) & (P >= 0.5)] = 2
    loss = l3_train.loss_fn(z[None, None], yl[None]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(tp, 1.0); opt.step()
    if step % 25 == 0:
        P1 = [predict(j) for j in range(n)]; cands.append(dict(step=step, contrast=contrast(P1), ap_test=ap_of(P1, test), ap_train=ap_of(P1, train), ap_all=ap_of(P1, range(n))))
        c = cands[-1]; print(f"  step {step}: AP not-trained {c['ap_test']:.3f} ({c['ap_test'] - cands[0]['ap_test']:+.3f}), trained {c['ap_train']:.3f}, all {c['ap_all']:.3f} | contrast {c['contrast']:+.4f} | loss {float(loss):.3f}", flush=True)
pick = max(cands, key=lambda c: c["contrast"]); s0 = cands[0]
print(f"RESULT {X} from {name} (seed {seed}): contrast picks step {pick['step']}: hand-label AP on frames not trained on {s0['ap_test']:.3f} -> {pick['ap_test']:.3f} ({pick['ap_test'] - s0['ap_test']:+.3f}); all frames {s0['ap_all']:.3f} -> {pick['ap_all']:.3f} | best step by truth: {max(cands, key=lambda c: c['ap_test'])['step']}", flush=True)
open(f"{R}/outputs/scorer_loss/strong_test.jsonl", "a").write(json.dumps(dict(scroll=X, start=name, seed=seed, cands=cands, pick=pick["step"], trace_precision=dict(all=tp_all, dense=tp_train, dense_and=tp_train_and))) + "\n")
