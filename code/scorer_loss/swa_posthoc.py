"""Post-hoc weight averaging of adaptation runs: the checkpoints at steps 25, 50 and 100 of a run are averaged (plain mean of the trainable
weights) and saved as a new run <run>_avg (file step100.pt), to be evaluated with a2_eval.py. Tests whether the step-to-step jumps in label AP
(each step trains on one 1 cm frame) are weight noise that averaging removes. usage: swa_posthoc.py RUN [RUN ...]   (A2_REGION picks the region)"""
import sys, os, torch
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
from a2_common import A2
for r in sys.argv[1:]:
    sd = [torch.load(f"{A2}/{r}/step{k:03d}.pt", map_location="cpu") for k in (25, 50, 100)]; os.makedirs(f"{A2}/{r}_avg", exist_ok=True)
    torch.save({n: sum(s[n].float() for s in sd) / len(sd) for n in sd[0]}, f"{A2}/{r}_avg/step100.pt"); print("saved", r + "_avg")
