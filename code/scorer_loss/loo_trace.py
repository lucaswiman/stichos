"""The 'unread scroll' test of label-free tracing, on the three scrolls that have hand labels (2026-11-19).
For scroll X (PHerc 0814, 0841 or 0009B): the ink model trained WITHOUT X (L3/ckpt/no<X>_s0, never saw X) plays the weak model, and X's 16
held-out 1 cm frames (8 from each of two segments; l3_infer.py) play the unread scroll. Nothing here uses X's labels except the final score.
  1. weak map of every frame; label-free readability of each frame = arrangement contrast (LetterSeg centre strength of the frame minus that
     of the same frame with its 128 px tiles shuffled, 8 shuffles)
  2. tracing refreshed every step (LetterSeg's ink output of the current map, >= 0.6 ink / <= 0.1 background, ordinary ink loss; no gradient
     through LetterSeg) on a chosen set of frames, training only the first layer (depth fusion, 7,425 weights) or all 35,073 adapted weights
  3. score: label AP on the hand labels of the frames NOT traced (and of the traced ones), before and after
MODE: top = trace on the 6 most readable frames | bottom = the 6 least readable | all = all 16 | rand = 6 random frames |
      oracle = ordinary ink loss on the HAND labels of the 6 most readable frames (what real labels on the target would give)
usage: loo_trace.py SCROLL MODE [SEED=0] [PARAMS=df|all] [STEPS=100]   -> appends a line to outputs/scorer_loss/loo_trace.jsonl"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/llm_labels", "code/scoring_eval", "code/scorer_loss", "code/letters_truth", "code/scoring_eval/hw"): sys.path.insert(0, f"{R}/{p}")
import teacher_model, l3_train, letterseg as LSM, pages as PG
from sklearn.metrics import average_precision_score
X = sys.argv[1]; mode = sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0; pset = sys.argv[4] if len(sys.argv) > 4 else "df"; steps = int(sys.argv[5]) if len(sys.argv) > 5 else 100
O = f"{R}/outputs/scoring_eval/L3"; fr = json.load(open(f"{O}/frames.json")); key = lambda q: "0814" if "814" in q else "0841" if "841" in q else "0009B"; idx = [i for i, f in enumerate(fr) if key(f["seg"]) == X]
cf = f"{O}/frame_ct.npy"
if not os.path.exists(cf):
    import l3_infer; np.save(cf + ".tmp.npy", np.stack(l3_infer.regions())); os.replace(cf + ".tmp.npy", cf)
CT = torch.from_numpy(np.load(cf, mmap_mode="r")[idx]).cuda(); LAB = torch.from_numpy(np.load(f"{O}/frame_lab.npy", mmap_mode="r")[idx]).cuda(); FWD = list(range(16)) + [15]; n = len(idx)
torch.manual_seed(seed); rng = np.random.default_rng(seed); gen = torch.Generator(device="cuda"); gen.manual_seed(seed)
model = teacher_model.HybridInk(); model.load_state_dict(torch.load(f"{O}/ckpt/no{X}_s0/step01200.pt", map_location="cpu", weights_only=True)["model"]); model = model.cuda().eval(); tp = []
for n_, p in model.named_parameters():
    ok = n_.startswith("depth_fusion.") or (pset == "all" and ".norm." in n_); p.requires_grad_(ok)
    if ok: tp.append(p)
LSN = LSM.load("foldA"); [p.requires_grad_(False) for p in LSN.parameters()]; w = np.hanning(130)[1:-1]; HW = torch.from_numpy(np.outer(w, w).astype(np.float32)).cuda()
vol = lambda i: CT[i][:, :, FWD].permute(2, 0, 1)     # [17,1152,1152] uint8
def tiles(v, pos, grad):
    out = []
    for s in range(0, len(pos), 81):
        x = teacher_model.robust_mad(torch.stack([v[:, a:a + 128, b:b + 128] for a, b in pos[s:s + 81]]).float()[:, None])
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16): out.append(model(x)[:, 0].float())
    return torch.cat(out)
@torch.no_grad()
def predict(i):   # blended map of frame i, [1024,1024]
    v = vol(i); pos = [(a, b) for a in range(0, 1025, 64) for b in range(0, 1025, 64)]; z = tiles(v, pos, False).sigmoid(); acc = torch.zeros(1152, 1152, device="cuda"); ws = torch.zeros(1152, 1152, device="cuda")
    for (a, b), p in zip(pos, z): acc[a:a + 128, b:b + 128] += p * HW; ws[a:a + 128, b:b + 128] += HW
    return (acc / ws.clamp_min(1e-6))[64:1088, 64:1088]
P9 = [(a, b) for a in range(0, 1152, 128) for b in range(0, 1152, 128)]
def frame_logits(i, k, fl):   # with grad; the region turned / mirrored before tiling and turned back after
    v = vol(i); v = v.flip(2) if fl else v; v = torch.rot90(v, k, (1, 2)); z = tiles(v, P9, True).view(9, 9, 128, 128).permute(0, 2, 1, 3).reshape(1152, 1152); z = torch.rot90(z, -k, (0, 1)); z = z.flip(1) if fl else z; return z[64:1088, 64:1088]
def ls(P): zi, zc, zh = LSN(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return torch.sigmoid(zi.float()), torch.sigmoid(zh.float())[0, 0]
@torch.no_grad()
def readability(P):
    h = ls(P)[1]; c = float(h.flatten().topk(40).values.mean()); B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128)
    s = np.mean([float(ls(B[torch.randperm(64, generator=gen, device="cuda")].view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024))[1].flatten().topk(40).values.mean()) for _ in range(8)]); return c - s, c
def ap_of(Ps, sel):
    ps = torch.cat([Ps[i][::2, ::2][LAB[i][::2, ::2] > 0] for i in sel]).cpu().numpy(); ys = torch.cat([(LAB[i][::2, ::2] == 2)[LAB[i][::2, ::2] > 0] for i in sel]).cpu().numpy(); return float(average_precision_score(ys, ps))
P0 = [predict(i) for i in range(n)]; RD = [readability(P) for P in P0]; order = np.argsort([-r[0] for r in RD])
with torch.no_grad(): TP = [float(((LAB[i] == 2) & (F.interpolate(ls(P0[i])[0], size=1024, mode="bilinear")[0, 0] >= 0.6)).sum() / (((LAB[i] > 0) & (F.interpolate(ls(P0[i])[0], size=1024, mode="bilinear")[0, 0] >= 0.6)).sum().clamp(min=1))) for i in range(n)]
train = {"top": list(order[:6]), "oracle": list(order[:6]), "bottom": list(order[-6:]), "all": list(range(n)), "rand": list(rng.permutation(n)[:6])}[mode]; test = [i for i in range(n) if i not in train] or list(range(n))
print(f"{X} {mode}: readability (contrast) of the 16 frames, best first: " + " ".join(f"{RD[i][0]:+.3f}" for i in order) + " | share of traced ink that is real, same order: " + " ".join(f"{TP[i]:.2f}" for i in order), flush=True)
opt = torch.optim.Adam(tp, lr=1e-3); base = [p.detach().clone() for p in tp]
for step in range(1, steps + 1):
    i = int(train[rng.integers(len(train))]); k = int(rng.integers(0, 4)); fl = bool(rng.integers(0, 2)); z = frame_logits(i, k, fl); yl = torch.zeros(1024, 1024, dtype=torch.uint8, device="cuda")
    if mode == "oracle": yl = LAB[i]
    else:
        with torch.no_grad(): t = F.interpolate(ls(z.sigmoid())[0], size=1024, mode="bilinear", align_corners=False)[0, 0]
        yl[t <= 0.1] = 1; yl[t >= 0.6] = 2
    loss = l3_train.loss_fn(z[None, None], yl[None]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(tp, 1.0); opt.step()
    if step % 25 == 0: print(step, f"loss {float(loss):.3f}", flush=True)
P1 = [predict(i) for i in range(n)]; RD1 = [readability(P) for P in P1]
res = dict(scroll=X, mode=mode, seed=seed, params=pset, steps=steps, train=[int(i) for i in train], ap_test0=ap_of(P0, test), ap_test1=ap_of(P1, test), ap_train0=ap_of(P0, train), ap_train1=ap_of(P1, train), ap_all0=ap_of(P0, range(n)), ap_all1=ap_of(P1, range(n)),
           contrast0=float(np.mean([r[0] for r in RD])), contrast1=float(np.mean([r[0] for r in RD1])), trace_precision_train=float(np.mean([TP[i] for i in train])), trace_precision_all=float(np.mean(TP)), update_norm=float(torch.sqrt(sum(((p.detach() - b) ** 2).sum() for p, b in zip(tp, base)))))
print(f"RESULT {X} {mode} ({pset}, seed {seed}): label AP on frames not traced {res['ap_test0']:.3f} -> {res['ap_test1']:.3f} ({res['ap_test1'] - res['ap_test0']:+.3f}) | on traced frames {res['ap_train0']:.3f} -> {res['ap_train1']:.3f} | readability {res['contrast0']:+.3f} -> {res['contrast1']:+.3f} | traced ink that is real: chosen frames {res['trace_precision_train']:.2f}, all {res['trace_precision_all']:.2f}", flush=True)
open(f"{R}/outputs/scorer_loss/loo_trace.jsonl", "a").write(json.dumps(res) + "\n")
if steps >= 100: torch.save({"upd": [(p.detach() - b).cpu() for p, b in zip(tp, base)]}, f"{R}/outputs/scorer_loss/xreg/loo_{X}_{mode}_{pset}_s{seed}.pt")
