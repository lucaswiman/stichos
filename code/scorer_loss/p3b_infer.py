"""Pilot 3b: 9 um HybridInk models on Scroll 1 downsampled to 9.6 um (s1_ds4_16pl.npy). AP vs T1 labels, D2 on the 64 E3 frames.
usage: p3b_infer.py NAME=CKPT[:rev] ..."""
import sys, json, time, numpy as np, torch, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/llm_labels")
import p_common as C, teacher_model
from e3_score import boxes
from sklearn.metrics import average_precision_score, roc_auc_score
O = C.OUT; ct = np.load(f"{O}/s1_ds4_16pl.npy", mmap_mode="r"); L = np.load(f"{O}/s1_ds4_lab.npz"); ink, sup = L["ink"], L["sup"]
FWD = list(range(16)) + [15]; REV = ([15] + list(range(16)))[::-1]
@torch.inference_mode()
def predict(model, pl, bs=64):
    w = np.hanning(130)[1:-1]; Wn = torch.from_numpy(np.outer(w, w).astype(np.float32)).cuda()
    reg = np.pad(np.asarray(ct), ((64, 64), (64, 64), (0, 0)), mode="reflect"); v = torch.from_numpy(reg[:, :, pl]).cuda().permute(2, 0, 1); n = v.shape[1]
    pos = [(a, b) for a in range(0, n - 128 + 1, 64) for b in range(0, n - 128 + 1, 64)]
    acc = torch.zeros(n, n, device="cuda"); ws = torch.zeros(n, n, device="cuda")
    for s in range(0, len(pos), bs):
        pp = pos[s:s + bs]; x = teacher_model.robust_mad(torch.stack([v[:, a:a + 128, b:b + 128] for a, b in pp]).float()[:, None])
        with torch.autocast("cuda", dtype=torch.bfloat16): z = model(x)[:, 0].float().sigmoid()
        for (a, b), p in zip(pp, z): acc[a:a + 128, b:b + 128] += p * Wn; ws[a:a + 128, b:b + 128] += Wn
    return (acc / ws.clamp_min(1e-6))[64:-64, 64:-64].cpu().numpy()
ms = C.load_d2(); cb, nb = boxes(); base = np.load(f"{C.R}/outputs/scoring_eval/E3/work_maps.npz")["baseline"].astype(np.float32) / 255
rs = np.random.default_rng(0); idx = np.flatnonzero(sup.ravel()); res = {}
def score(P, name):
    Pw = cv2.resize(P, (562, 562), interpolation=cv2.INTER_AREA)
    d2 = np.array([C.d2_hard(ms, np.ascontiguousarray(Pw[y:y + s, x:x + s])) for y, x, s in nb])
    r = dict(AP=float(average_precision_score(ink.ravel()[idx], P.ravel()[idx])), AUROC=float(roc_auc_score(ink.ravel()[idx], P.ravel()[idx])), ink_frac=float((P > .5).mean()),
             D2_mean=float(d2.mean()), D2_pos_frames=int((d2 > 0).sum()), corr_canonical=float(np.corrcoef(Pw.ravel(), base.ravel())[0, 1]))
    res[name] = r; print(name, r, flush=True); cv2.imwrite(f"{O}/p3_map_{name}.png", (np.clip(P, 0, 1) * 255).astype(np.uint8)); return d2
# reference: canonical 2.4 um map on the same grid
canon = cv2.resize(cv2.imread(f"{C.R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
score(canon, "canonical_2um_ds4")
for a in sys.argv[1:]:
    name, ck = a.split("=", 1); rev = ck.endswith(":rev"); ck = ck[:-4] if rev else ck; t0 = time.time()
    d = torch.load(ck, map_location="cpu", weights_only=True); m = teacher_model.HybridInk(); m.load_state_dict(d["model"]); m = m.cuda().eval()
    P = predict(m, REV if rev else FWD); print(name, "inference s", round(time.time() - t0), flush=True); score(P, name); np.save(f"{O}/p3_map_{name}.npy", P.astype(np.float16)); del m
json.dump(res, open(f"{O}/p3_results.json", "w"), indent=1)
