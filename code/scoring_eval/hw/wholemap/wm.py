"""Whole-map handwriting measures (differentiable). The frozen letter classifier is run convolutionally over an entire ink map
in each of the 8 orientations (4 quarter-turns x mirror). At every 128 px window (stride 32) it gives a posterior over 24 letters + 'not a letter'.
  evidence_v = mean over the map of (1 - p(not a letter)) in orientation v
  coherence  = how much one orientation dominates over the map: max_v evidence_v - mean_v evidence_v   (soft max, so it has a gradient)
Real writing has one 'up' everywhere, so small per-window orientation preferences add up over a whole map; blobs have none.
The measure asks whether some orientation wins, not which, so mirrored text scores the same."""
import sys, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw"); sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scorer_loss")
import hw_model as H
R = H.R; dev = torch.device("cuda")
def load_letters(names=None):
    ms = []
    for ck in (names or H.LETTER):
        c = torch.load(H.run_path(ck), map_location="cpu", weights_only=False); m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(512, len(c["letters"])); m.load_state_dict(c["model"])
        m = m.to(dev).eval(); [p.requires_grad_(False) for p in m.parameters()]; ms.append(m)
    return ms
def dense_probs(m, S, win=4):
    """S [B,1,H,W] in [0,1] -> class probabilities [B,25,h,w] for every 128 px window at stride 32."""
    x = (S.repeat(1, 3, 1, 1) - 0.45) / 0.25; x = m.maxpool(m.relu(m.bn1(m.conv1(x)))); f = m.layer4(m.layer3(m.layer2(m.layer1(x))))
    f = F.avg_pool2d(f, win, 1) if min(f.shape[-2:]) >= win else f.mean((2, 3), keepdim=True)
    return F.softmax(F.conv2d(f, m.fc.weight[:, :, None, None], m.fc.bias), 1)
def views(S):
    for k in range(4):
        v = torch.rot90(S, k, (2, 3)); yield v; yield v.flip(3)
def norm_map(P, M=None):
    """whole-map normalisation with a gradient: 0 below the top-28% value of the map, 1 above the top-5% value (band-mean thresholds)."""
    from d3_common import band_norm_b
    return band_norm_b(P[None] if P.dim() == 2 else P, M)[0][:, None]
def measures(ms, S, tau=0.02):
    """S [1,1,H,W] normalised map. returns dict of scalar tensors (differentiable) and the per-view evidence."""
    ev, cf = [], []
    for v in views(S):
        p = torch.stack([dense_probs(m, v) for m in ms]).mean(0); ev.append((1 - p[:, 24]).mean()); cf.append(p[:, :24].max(1).values.mean())
    ev, cf = torch.stack(ev), torch.stack(cf); smax = lambda x: tau * torch.logsumexp(x / tau, 0) - tau * np.log(len(x))
    return dict(evidence=smax(ev), coherence=smax(ev) - ev.mean(), conf=smax(cf), conf_coherence=smax(cf) - cf.mean(), ev=ev.detach(), cf=cf.detach())
