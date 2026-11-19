import sys, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss"); from a2_common import *
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); import hw_model as HW
class I5(nn.Module):
    def __init__(s_, f, ck):
        super().__init__(); m = torchvision.models.resnet18(weights=None); c = torch.load(HW.run_path(ck), map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
        m.fc = nn.Identity(); s_.m = m; s_.h = nn.Linear(512, 1); s_.h.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/idea5/idea5_linear_head{f}.pt"))
    def forward(s_, x): return s_.h(s_.m((x.repeat(1, 3, 1, 1) - 0.45) / 0.25))
class GST(nn.Module):
    def __init__(s_, f, ck):
        super().__init__(); m = torchvision.models.resnet18(weights=None); c = torch.load(HW.run_path(ck), map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
        m.fc = nn.Identity(); s_.m = m; s_.h = nn.Linear(512, 1); s_.h.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/gestalt/gestalt_letter_head{f}.pt", map_location="cpu"))
    def forward(s_, x): return s_.h(s_.m((F.avg_pool2d(x, 2).repeat(1, 3, 1, 1) - 0.45) / 0.25))
I5E = Ens("D2", [I5(f, ck).to(dev) for f, ck in enumerate(HW.LETTER)]); GE = Ens("D2", [GST(f, ck).to(dev) for f, ck in enumerate(HW.LETTER)], size=384)
ct, ink, sup, canon, pub = load_data(); P0 = np.load(f"{A2}/none/map000.npy").astype(np.float32)
def sc(P):
    P = torch.from_numpy(P).to(dev)
    with torch.no_grad():
        a = torch.cat([I5E.value(torch.stack([P[y:y + 1024, x:x + 1024] for x in range(0, 2049, 512)])) for y in range(0, 2049, 512)]); g = torch.cat([GE.value(torch.stack([P[y:y + 1536, x:x + 1536] for x in range(0, 1537, 512)])) for y in range(0, 1537, 512)])
    return a.cpu().numpy(), g.cpu().numpy()
for n, P in (("start", P0), ("standard", canon), ("public 9um", pub)):
    a, g = sc(P); print(os.environ.get("A2_REGION", "r1"), n, "Idea 5 mean %.3f sd %.3f | gestalt mean %.3f sd %.3f" % (a.mean(), a.std(), g.mean(), g.std()))
