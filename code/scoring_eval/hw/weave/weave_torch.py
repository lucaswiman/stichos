"""Differentiable weave index. weave_energy(P) -> [B] (same definition as weave_index.py; band 6-25 cyc/mm, wedges +-5 deg about the image axes
(fx axis = vertical fibres, fy axis = horizontal fibres), off-axis >= 15 deg, ring-matched). P: [B,1,H,W] probabilities at ~9.6 um/px.
Tiles T x T (T=512, or the largest of 512/256 that fits), Hann window, step T/2, energy pooled over tiles. Returns the (larger = more weave) index; use as a penalty.
Axis tilt: the CT shows the horizontal-fibre axis ~2 deg off the image axis; wedges are +-5 so they still cover it."""
import numpy as np, torch, torch.nn.functional as F
from weave_index import wmask
_M = {}
def _masks(T, pitch, dev, band, hw):
    k = (T, pitch, str(dev), band, hw)
    if k not in _M:
        w, b = wmask(T, pitch, band=band, hw=hw)[:2]; _M[k] = (torch.tensor(w, dtype=torch.float32, device=dev), torch.tensor(b, dtype=torch.float32, device=dev), torch.hann_window(T, periodic=False, device=dev))
    return _M[k]
def weave_energy(P, pitch_um=9.6, T=None, band=(6.0, 25.0), hw=5.0, reduction="none"):
    B, C, H, W = P.shape; T = T or (512 if min(H, W) >= 512 else 256 if min(H, W) >= 256 else min(H, W))
    wm, bm, hn = _masks(T, pitch_um, P.device, band, hw); win = hn[:, None] * hn[None, :]
    x = F.unfold(P.float(), kernel_size=T, stride=T // 2)                      # [B, T*T, n_tiles]
    x = x.transpose(1, 2).reshape(B, -1, T, T); x = (x - x.mean((-1, -2), keepdim=True)) * win
    S = torch.fft.fft2(x).abs() ** 2                                             # [B, n, T, T]
    num = (S * wm).sum((1, 2, 3)); den = (S * bm).sum((1, 2, 3)).clamp_min(1e-20)
    out = num / den; return out if reduction == "none" else out.mean()
