"""E6 knob sweep: public 9um HybridInk on the 48 L3 frames. usage: e6_infer.py [--smoke N --outdir D] NAME...
NAME: base | k1_s0.5 | k2_d0.5 | k3a_rev | k3b_mirror | k3c_rot90 | k4_g0.4 | k4_gam0.5 | k5_sig0.1_seed1 | k6_nostride | k7_tta"""
import sys, time, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/llm_labels")
import l3_infer as L, teacher_model
R = L.R; CTX = L.CTX; S = L.S; BS = 48
CK = f"{R}/models/ink9um/hybrid_3d2d-seed42/step-075000.pth"
def parse(n):
    c = dict(scale=1.0, dscale=1.0, rev=0, view=[(0, 0)], gain=1.0, gamma=1.0, wsig=0.0, wseed=1, stride=64)
    if n == "base": pass
    elif n.startswith("k1_s"): c["scale"] = float(n[4:])
    elif n.startswith("k2_d"): c["dscale"] = float(n[4:])
    elif n == "k3a_rev": c["rev"] = 1
    elif n == "k3b_mirror": c["view"] = [(0, 1)]
    elif n == "k3c_rot90": c["view"] = [(1, 0)]
    elif n.startswith("k4_g") and not n.startswith("k4_gam"): c["gain"] = float(n[4:])
    elif n.startswith("k4_gam"): c["gamma"] = float(n[6:])
    elif n.startswith("k5_sig"): a, _, b = n[6:].partition("_seed"); c["wsig"] = float(a); c["wseed"] = int(b or 1)
    elif n == "k6_nostride": c["stride"] = 128
    elif n == "k7_tta": c["view"] = [(k, f) for k in range(4) for f in (0, 1)]
    else: raise ValueError(n)
    return c
def planes(v, c):  # v: (16,H,W) float 0..255 -> (17,H,W) with depth knobs, last plane repeated (like FWD)
    if c["rev"]: v = v.flip(0)
    if c["dscale"] != 1.0:
        z = (7.5 + (torch.arange(16, device=v.device).float() - 7.5) * c["dscale"]).clamp(0, 15); a = z.floor().long(); b = (a + 1).clamp(max=15); w = (z - a.float())[:, None, None]
        v = (1 - w) * v[a] + w * v[b]
    return torch.cat([v, v[-1:]], 0)
def dih(x, k, f):
    if f: x = x.flip(-1)
    return torch.rot90(x, k, (-2, -1))
def undo(x, k, f):
    x = torch.rot90(x, -k, (-2, -1)); return x.flip(-1) if f else x
@torch.inference_mode()
def predict(model, reg, c):
    dev = "cuda"; v = torch.from_numpy(reg).to(dev).permute(2, 0, 1).float()  # (16,H,W)
    if c["gain"] != 1.0: v = (v * c["gain"]).clamp(0, 255)
    if c["gamma"] != 1.0: v = (v / 255).pow(c["gamma"]) * 255
    v = planes(v, c); N0 = v.shape[1]; s = c["scale"]; n = int(round(N0 * s))
    if n != N0: v = F.interpolate(v[None], size=(n, n), mode="area" if s < 1 else "bilinear", **({} if s < 1 else dict(align_corners=False)))[0]
    W = L.hann(); st = c["stride"]; g = list(range(0, n - 128 + 1, st)); g += [n - 128] if g[-1] != n - 128 else []
    pos = [(a, b) for a in g for b in g]; acc = torch.zeros(n, n, device=dev); ws = torch.zeros(n, n, device=dev)
    for i in range(0, len(pos), BS):
        pp = pos[i:i + BS]; x0 = torch.stack([v[:, a:a + 128, b:b + 128] for a, b in pp]); z = 0
        for k, f in c["view"]:
            x = teacher_model.robust_mad(dih(x0, k, f)[:, None])
            with torch.autocast("cuda", dtype=torch.bfloat16): o = model(x)[:, 0].float().sigmoid()
            z = z + undo(o, k, f)
        z = z / len(c["view"])
        for (a, b), p in zip(pp, z): acc[a:a + 128, b:b + 128] += p * W; ws[a:a + 128, b:b + 128] += W
    P = acc / ws.clamp_min(1e-6)
    if n != N0: P = F.interpolate(P[None, None], size=(N0, N0), mode="bilinear" if s < 1 else "area", **({"align_corners": False} if s < 1 else {}))[0, 0]
    return P[CTX:CTX + S, CTX:CTX + S].clamp(0, 1).cpu().numpy().astype(np.float16)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="+"); ap.add_argument("--smoke", type=int, default=0); ap.add_argument("--outdir", default=f"{R}/outputs/scoring_eval/E6/maps")
    a = ap.parse_args(); import os; os.makedirs(a.outdir, exist_ok=True)
    regs = L.regions(); regs = regs[:a.smoke] if a.smoke else regs
    d = torch.load(CK, map_location="cpu", weights_only=True); sd0 = d["model"]; print("planes in ckpt:", d.get("planes"), flush=True)
    for name in a.names:
        out = f"{a.outdir}/{name}.npy"
        if os.path.exists(out): print("skip", name); continue
        c = parse(name); m = teacher_model.HybridInk(); m.load_state_dict(sd0); m = m.cuda().eval()
        if c["wsig"] > 0:
            g = torch.Generator().manual_seed(c["wseed"] + 1000)
            with torch.no_grad():
                for _, p in m.named_parameters():
                    if p.ndim >= 2: p.mul_(1 + c["wsig"] * torch.randn(p.shape, generator=g).to(p.device, p.dtype))
        t0 = time.time(); P = np.stack([predict(m, r, c) for r in regs]); np.save(out, P)
        print(name, P.shape, "mean %.4f" % float(P.mean()), "%.0fs" % (time.time() - t0), flush=True); del m; torch.cuda.empty_cache()
