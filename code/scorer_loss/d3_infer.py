"""New inference on the 48 L3 held-out frames: public 9um HybridInk and L3 main_s1200, real CT and block-shuffled CT (64 px blocks, in-plane).
usage: d3_infer.py [--smoke]"""
import sys, numpy as np, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/llm_labels")
import l3_infer as L, teacher_model
R = L.R; O = R / "outputs/scorer_loss/D3"; smoke = "--smoke" in sys.argv
regs = L.regions()
if smoke: regs = regs[:2]
def shuf(x, seed=1):
    h, w = x.shape[:2]; b = x.reshape(h // 64, 64, w // 64, 64, *x.shape[2:]).swapaxes(1, 2); s = b.shape; b = b.reshape(s[0] * s[1], *s[2:])
    return b[np.random.default_rng(seed).permutation(len(b))].reshape(s).swapaxes(1, 2).reshape(x.shape)
sregs = [shuf(r) for r in regs]
for name, ck in (("public", f"{R}/models/ink9um/hybrid_3d2d-seed42/step-075000.pth"), ("s1200", f"{R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt")):
    d = torch.load(ck, map_location="cpu", weights_only=True); m = teacher_model.HybridInk(); m.load_state_dict(d["model"]); m = m.cuda().eval(); pl = d.get("planes", L.FWD)
    for kind, rr in (("real", regs), ("shuf", sregs)):
        P = np.stack([L.predict(m, r, pl) for r in rr]); print(name, kind, P.shape, float(P.mean()), flush=True)
        if not smoke: np.save(O / f"l3x_{name}_{kind}.npy", P)
