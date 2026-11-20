"""Average several files of adapted weights (the 35,073 weights a2_adapt.py trains, saved as step100.pt) into one file, and optionally write a
full checkpoint that a2_adapt.py can start from (env A2_CKPT). Label-free: only weight files go in.
usage: mk_round.py OUT.pt IN1.pt [IN2.pt ...]      -> OUT.pt (mean of the inputs) and OUT_full.pt (the weak model with those weights put in)"""
import sys, torch
R = "/home/lucaswiman/personal/scrollprize"
out, ins = sys.argv[1], sys.argv[2:]
sds = [torch.load(p, map_location="cpu") for p in ins]
mean = {k: torch.stack([sd[k].float() for sd in sds]).mean(0) for k in sds[0]}
torch.save(mean, out)
d = torch.load(f"{R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt", map_location="cpu", weights_only=True)
m = d["model"]
for k, v in mean.items():
    assert k in m and m[k].shape == v.shape, k
    m[k] = v.to(m[k].dtype)
torch.save({"model": m}, out.replace(".pt", "_full.pt"))
print("mean of", len(ins), "files ->", out, "| weights", sum(v.numel() for v in mean.values()))
