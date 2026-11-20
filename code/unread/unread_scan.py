"""Run ink models over whole rendered segments of unread scrolls and score the maps label-free (2026-11-20).
Each segment folder holds ct96.npy [H, W, 16] (render_segment.py or prep_unread.py). For every model: the full ink map (128 px tiles, stride
64, Hann blend) saved to <segment>/maps/<NAME>.npy, and the arrangement contrast (LetterSeg centre strength on 1 cm frames minus the same
frames with their 128 px tiles shuffled; both LetterSeg folds, neither saw these scrolls) over frames that are >= MINV non-empty.
Models: NAME=weak | NAME=ckpt:<full HybridInk checkpoint> | NAME=<file of adapted weights applied to the weak model>; a ':rev' suffix on
NAME runs the model on the reversed depth order (names then end in _rev).
usage: unread_scan.py SEGDIR[,SEGDIR...] NAME=SPEC [NAME=SPEC ...]   -> prints a table, appends outputs/scorer_loss/unread_scan.jsonl"""
import sys, os, json, numpy as np, torch, torch.nn.functional as F
R = "/home/lucaswiman/personal/scrollprize"
for p in ("code/scorer_loss", "code/letters_truth", "code/scoring_eval/hw", "code/llm_labels"): sys.path.insert(0, f"{R}/{p}")
import a2_common as AC, teacher_model, letterseg as LSM, pages as PG
MINV = float(os.environ.get("SCAN_MINV", "0.8")); WEAK = f"{R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt"
segs = sys.argv[1].split(","); specs = [a.split("=", 1) for a in sys.argv[2:]]; nets = [LSM.load(t) for t in ("foldA", "foldB")]
def build(spec):
    m = teacher_model.HybridInk(); base = spec[5:] if spec.startswith("ckpt:") else os.environ.get("SCAN_BASE", WEAK)   # SCAN_BASE: the full checkpoint adapted weights are applied to (default the weak model)
    m.load_state_dict({k: v.float() for k, v in torch.load(base, map_location="cpu", weights_only=True)["model"].items()})
    if spec != "weak" and not spec.startswith("ckpt:"):
        sd = torch.load(spec, map_location="cpu"); ps = dict(m.named_parameters())
        for k, v in sd.items(): ps[k].data.copy_(v)
    return m.cuda().eval()
def shuf(P, g):
    B = P.view(8, 128, 8, 128).permute(0, 2, 1, 3).reshape(64, 128, 128); B = B[torch.randperm(64, generator=g, device=P.device)]
    return B.view(8, 8, 128, 128).permute(0, 2, 1, 3).reshape(1024, 1024)
@torch.no_grad()
def ctr(net, P):
    zi, zc, zh = net(PG.soft_rank(F.adaptive_avg_pool2d(P[None, None], 192)).view(1, 1, 192, 192)); return float(torch.sigmoid(zh.float())[0, 0].flatten().topk(40).values.mean())
def load_seg(d):
    ct = np.load(f"{d}/ct96.npy", mmap_mode="r"); v = np.asarray(ct[:, :, 7]) > 0; ys, xs = np.nonzero(v); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h = max(1024, -(-(y1 - y0) // 64) * 64); w = max(1024, -(-(x1 - x0) // 64) * 64); out = np.zeros((h, w, 16), np.uint8); out[:y1 - y0, :x1 - x0] = ct[y0:y1, x0:x1]
    return out, out[:, :, 7] > 0, (int(y0), int(x0))
table = {}
for d in segs:
    ct, ne, org = load_seg(d); name = os.path.basename(d.rstrip("/")); os.makedirs(f"{d}/maps", exist_ok=True); json.dump(dict(origin=org, shape=list(ne.shape)), open(f"{d}/maps/crop.json", "w"))
    frames = [(y, x) for y in range(0, ne.shape[0] - 1023, 128) for x in range(0, ne.shape[1] - 1023, 128) if ne[y:y + 1024, x:x + 1024].mean() >= MINV]
    for nm, spec in specs:
        rev = nm.endswith(":rev"); nm2 = nm[:-4] + "_rev" if rev else nm; model = build(spec)
        v = AC.to_vol(np.ascontiguousarray(ct[:, :, ::-1]) if rev else ct); M = AC.full_map(model, v).astype(np.float32); M[~ne] = 0; np.save(f"{d}/maps/{nm2}.npy", M.astype(np.float16)); del model, v
        T = torch.from_numpy(M).cuda(); cs = []
        for net in nets:
            g = torch.Generator(device="cuda"); g.manual_seed(0); cs.append([ctr(net, T[y:y + 1024, x:x + 1024]) - ctr(net, shuf(T[y:y + 1024, x:x + 1024], g)) for y, x in frames])
        c = float(np.mean(cs)) if frames else float("nan"); table.setdefault(nm2, []).append((name, c, len(frames), float((M[ne] > 0.5).mean())))
        print(f"{name:18s} {nm2:14s} contrast {c:+.4f} over {len(frames):3d} frames | area {ne.mean() * ne.size * 9.216e-7:.1f} cm2 | share of map > 0.5: {float((M[ne] > 0.5).mean()):.3f}", flush=True)
        open(f"{R}/outputs/scorer_loss/unread_scan.jsonl", "a").write(json.dumps(dict(seg=name, model=nm2, contrast=c, frames=len(frames), per_frame=[float(x) for x in np.mean(cs, 0)] if frames else [], per_frame_folds=[[float(x) for x in c_] for c_ in cs] if frames else [], frame_pos=frames)) + "\n")
print("== frame-weighted mean contrast over all segments")
for nm, rows in table.items():
    n = sum(r[2] for r in rows); print(f"{nm:14s} {sum(r[1] * r[2] for r in rows if r[2]) / max(n, 1):+.4f}  ({n} frames)")
