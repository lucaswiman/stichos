"""Scorer arms for the 'handwriting model as base' test. Input: soft rank map (B,1,192,192) in [0,1].
R192  = the existing scorer (random init, 1-channel, 192 px)            [weights: E2/oof_a_fold*.pt]
R384  = random init, input upsampled x2 (control for resolution)
H384  = initialised from the Greek letter classifier, fine-tuned (lr 1e-3, same recipe), input x2 so a letter is ~128 px as in letter training
H384lo= same, lr 1e-4
H384fz= letter classifier backbone frozen, only a new linear head trained"""
import torch, torch.nn as nn, torch.nn.functional as F, torchvision
R = "/home/lucaswiman/personal/scrollprize"
LETTER = ["A_plain", "B_curriculum", "C_realbg", "I_realbg_hn", "FC_realbg"]     # one letter checkpoint per fold
ARMS = {"R192": dict(up=1, init=None, lr=1e-3, freeze=False), "R384": dict(up=2, init=None, lr=1e-3, freeze=False),
        "H384": dict(up=2, init="letter", lr=1e-3, freeze=False), "H384lo": dict(up=2, init="letter", lr=1e-4, freeze=False),
        "H384fz": dict(up=2, init="letter", lr=1e-3, freeze=True),
        # native 192 px input: the letter classifier's training letters (~57 px ink in 128 px crops) match letters in the 192 px frames (~64 px),
        # so the x2 upsampling above was the wrong scale for it
        "H192lo": dict(up=1, init="letter", lr=1e-4, freeze=False), "H192fz": dict(up=1, init="letter", lr=1e-3, freeze=True)}
def run_path(r):
    import os
    p = f"{R}/outputs/greek_htr/runs/{r}/model.pt"; return p if os.path.exists(p) else f"{R}/outputs/hs_v2/runs/{r}/model.pt"
class Net(nn.Module):
    def __init__(self, arm, fold, load_letter=True):
        super().__init__(); c = ARMS[arm]; self.up, self.letter, self.freeze = c["up"], c["init"] == "letter", c["freeze"]
        m = torchvision.models.resnet18(weights=None)
        if self.letter:
            if load_letter:
                ck = torch.load(run_path(LETTER[fold]), map_location="cpu", weights_only=False)
                assert ck["arch"] == "resnet18" and ck["variant"] in ("plain", "curriculum", "realbg") and not ck.get("args", {}).get("center", 0) and ck.get("unet") is None
                m.fc = nn.Linear(512, len(ck["letters"])); m.load_state_dict(ck["model"])
            m.fc = nn.Linear(512, 1)
        else:
            m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(512, 1)
        self.m = m
        if self.freeze:
            for n, p in m.named_parameters(): p.requires_grad = n.startswith("fc.")
    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            for k, mod in self.m.named_children():
                if k != "fc": mod.eval()
        return self
    def forward(self, x):
        if self.up != 1: x = F.interpolate(x, scale_factor=self.up, mode="bilinear", align_corners=False)
        if self.letter: x = (x.repeat(1, 3, 1, 1) - 0.45) / 0.25          # greek_htr/train.py::prep
        return self.m(x)
def load_arm(arm, dev):
    ms = []
    for f in range(5):
        if arm == "R192":
            m = Net(arm, f); m.m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_a_fold{f}.pt"))
        else:
            m = Net(arm, f, load_letter=False); m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/HW/{arm}/fold{f}.pt"))
        ms.append(m.to(dev).eval())
    return ms
@torch.no_grad()
def views_logit(m, xb):
    l = 0
    for k in range(4):
        for f in (False, True):
            v = torch.rot90(xb, k, (2, 3)); v = v.flip(3) if f else v; l = l + m(v)[:, 0]
    return l / 8
