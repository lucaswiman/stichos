"""argus-v3 at every depth of the slab (ds_slab.py), in both depth orders (2026-11-20). For window start i0 (planes i0..i0+15 of the slab,
i.e. centred  k_c = KMIN + i0 + 7.5  planes of 9.6 um from the published w058 surface along +n): 'up' feeds the planes in increasing k,
'down' in decreasing k. 256 px tiles, stride 128, Hann blend, no test-time augmentation.
usage: ds_argus.py [STEP=3] [TAG=""]  -> data/pherc1447_scan/maps_{up,down}<TAG>.npy [n_offsets, h, w] uint8 (probability * 255), offsets<TAG>.json"""
import sys, os, json, time, numpy as np, torch
R = "/home/lucaswiman/personal/scrollprize"; SC = f"{R}/data/pherc1447_scan"; STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 3; TAG = sys.argv[2] if len(sys.argv) > 2 else ""; TILE = 256; KMIN = -84
for p in ("code/scorer_loss", "code/unread"): sys.path.insert(0, f"{R}/{p}")
os.environ["A2_CKPT"] = f"{R}/models/argus-v3/argus-v3.pth"
import a2_common as AC, teacher_model
model, _ = AC.load_model(train=False); wv = np.hanning(TILE + 2)[1:-1]; HW = torch.from_numpy(np.outer(wv, wv).astype(np.float32)).cuda(); BS = 24
slab = np.load(f"{SC}/w058_slab.npy", mmap_mode="r"); K, h, w = slab.shape; valid = np.load(f"{SC}/valid.npy")
vp = np.pad(valid, TILE, mode="reflect"); n0, n1 = vp.shape; pos = [(y, x) for y in range(0, n0 - TILE + 1, TILE // 2) for x in range(0, n1 - TILE + 1, TILE // 2) if vp[y:y + TILE, x:x + TILE].any()]
i0s = [i for i in range(76 % STEP, K - 15, STEP)]; json.dump(dict(i0=i0s, k_centre=[KMIN + i + 7.5 for i in i0s], step=STEP), open(f"{SC}/offsets{TAG}.json", "w")); print("offsets", len(i0s), "tiles per map", len(pos), flush=True)
@torch.no_grad()
def run(v):   # v [16+1 planes, n0, n1] uint8 cuda
    acc = torch.zeros(n0, n1, device="cuda"); ws = torch.zeros(n0, n1, device="cuda")
    for s in range(0, len(pos), BS):
        x = torch.stack([v[:, y:y + TILE, x_:x_ + TILE] for y, x_ in pos[s:s + BS]]).float()
        with torch.autocast("cuda", dtype=torch.bfloat16): pr = model(teacher_model.robust_mad(x[:, None]))[:, 0].float().sigmoid()
        for (y, x_), p in zip(pos[s:s + BS], pr): acc[y:y + TILE, x_:x_ + TILE] += p * HW; ws[y:y + TILE, x_:x_ + TILE] += HW
    return ((acc / ws.clamp_min(1e-6))[TILE:TILE + h, TILE:TILE + w] * 255).round().byte().cpu().numpy()
out = {d: np.lib.format.open_memmap(f"{SC}/maps_{d}{TAG}.npy", mode="w+", dtype=np.uint8, shape=(len(i0s), h, w)) for d in ("up", "down")}; t0 = time.time(); vm = torch.from_numpy(valid).cuda()
for j, i0 in enumerate(i0s):
    ct = torch.from_numpy(np.ascontiguousarray(slab[i0:i0 + 16])).cuda()   # [16, h, w]
    for d in ("up", "down"):
        c = ct if d == "up" else ct.flip(0); c = torch.nn.functional.pad(c[None].float(), (TILE, TILE, TILE, TILE), mode="reflect")[0].byte()[AC.FWD]
        out[d][j] = run(c) * valid
    print(f"offset {j + 1}/{len(i0s)} k_c {KMIN + i0 + 7.5:+.1f} | {time.time() - t0:.0f}s | {2 * (j + 1) * len(pos) / (time.time() - t0):.0f} tiles/s | ink share up {float((out['up'][j] > 127).sum()) / valid.sum():.3f} down {float((out['down'][j] > 127).sum()) / valid.sum():.3f}", flush=True)
for d in out: out[d].flush()
