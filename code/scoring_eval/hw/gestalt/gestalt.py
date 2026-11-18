"""Gestalt scorer G (2 cm frames, letters ~32 px at 192 px input). gestalt_fn(tag) -> fn(numpy [N,192,192] rank-normalised frames) -> [N] scores. tags: gestalt_letter, gestalt_imagenet"""
import sys, os, numpy as np, torch, torch.nn as nn, torchvision
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw")
import pages, hw_model as H
R = pages.R; O = f"{R}/outputs/scoring_eval/HW/gestalt"; dev = torch.device("cuda")
def backbone(bb, ck):
    m = torchvision.models.resnet18(weights=None)
    if bb == "letter": c = torch.load(H.run_path(ck), map_location="cpu", weights_only=False); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
    else: m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"), map_location="cpu"))
    m.fc = nn.Identity(); return m.to(dev).eval().requires_grad_(False)
def feat(m, x):
    with torch.autocast("cuda", dtype=torch.bfloat16): return m((x.repeat(1, 3, 1, 1) - 0.45) / 0.25).float()
def gestalt_fn(tag):
    bb = tag.split("_")[1]; nets = []
    for f, ck in enumerate(H.LETTER):
        p = f"{O}/{tag}_head{f}.pt"
        if not os.path.exists(p): break
        h = nn.Linear(512, 1).to(dev); h.load_state_dict(torch.load(p, map_location=dev)); nets.append((backbone(bb, ck), h.eval()))
    @torch.no_grad()
    def fn(S):
        out = np.zeros(len(S))
        for i in range(0, len(S), 128):
            x = torch.from_numpy(S[i:i + 128].astype(np.float32)).to(dev)[:, None]; l = 0
            for m, h in nets:
                for k in range(4):
                    for fl in (False, True):
                        v = torch.rot90(x, k, (2, 3)); v = v.flip(3) if fl else v; l = l + h(feat(m, v))[:, 0]
            out[i:i + 128] = (l / (8 * len(nets))).cpu().numpy()
        return out
    return fn
