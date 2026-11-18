"""Score with a D2 ensemble (5 fold models x 8 dihedral views, mean logit), mirroring code/scoring_eval/e3_d2.py.
usage: from score import load_d2, logit_S, d2_frame
  ms = load_d2()                       # original D2 (outputs/scoring_eval/E2/oof_a_fold*.pt)
  ms = load_d2(fine-tuned dir)         # e.g. outputs/fable_distill/d2_ft  (fold{k}.pt)
  logit_S(ms, S)  S: soft rank map (any size, resized to 192) -> float;  d2_frame(ms, P, M=None, blur=0) from a probability-map frame."""
import sys, numpy as np, torch, torch.nn as nn, torchvision, cv2
R = "/home/lucaswiman/personal/scrollprize"; sys.path.insert(0, f"{R}/code/scoring_eval")
dev = torch.device("cuda"); FT_DIR = f"{R}/outputs/fable_distill/d2_ft"
def make():
    m = torchvision.models.resnet18(weights=None); m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.fc = nn.Linear(512, 1); return m.to(dev)
def load_d2(d=None):
    ms = []
    for f in range(5):
        m = make(); m.load_state_dict(torch.load(f"{R}/outputs/scoring_eval/E2/oof_a_fold{f}.pt" if d is None else f"{d}/fold{f}.pt")); ms.append(m.eval())
    return ms
@torch.no_grad()
def logits_batch(ms, X):
    """X: (n,192,192) float32 -> (n,) ensemble mean logit (5 models x 8 views)."""
    out = []
    for i in range(0, len(X), 64):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + 64])).to(dev)[:, None]; l = 0
        for m in ms:
            m.eval()
            for k in range(4):
                for fl in (False, True):
                    v = torch.rot90(xb, k, (2, 3)); v = v.flip(3) if fl else v; l = l + m(v)[:, 0]
        out.append((l / (8 * len(ms))).cpu().numpy())
    return np.concatenate(out)
def logit_S(ms, S):
    return float(logits_batch(ms, cv2.resize(S, (192, 192), interpolation=cv2.INTER_LINEAR)[None])[0])
def d2_frame(ms, P, M=None, blur=0.0):
    import e1_core as E
    P = np.ascontiguousarray(P.astype(np.float32)); M = np.ones(P.shape, bool) if M is None else M
    if blur > 0: P = cv2.GaussianBlur(P, (0, 0), blur)
    return logit_S(ms, E.rank_maps_eq(P, M)[1])
