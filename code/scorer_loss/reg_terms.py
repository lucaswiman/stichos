"""Extra regularisers for the label-free adaptation experiments (A2 on Scroll 1 regions, A3 on other scrolls).
spec_term(P): spectral organisation of the frame's ink map, contrast-free. The frame is reduced to 192 px (52.5 um/px), band-normalised like
the scorers' input, and its power spectrum is split by period: 'fine' < 16 px (under 0.8 mm: speckle, papyrus weave), 'stroke' 16-96 px
(0.8-5 mm: strokes and letters). Returns fine share minus stroke share (in [-1, 1]); minimising it moves structure from speckle scale to
stroke scale. On real maps a low fine share and a high stroke share both go with higher label AP (reg/diffuse_diag.py)."""
import torch, torch.nn.functional as F
from d3_common import band_norm_b
_c = {}
def _grid(dev):
    if dev not in _c:
        fy = torch.fft.fftfreq(192, d=1.0)[:, None]; fx = torch.fft.rfftfreq(192, d=1.0)[None]
        _c[dev] = ((torch.sqrt(fy ** 2 + fx ** 2) * 192).to(dev), torch.outer(torch.hann_window(192), torch.hann_window(192)).to(dev))
    return _c[dev]
def spec_term(P, M=None):
    RAD, W = _grid(P.device); x = F.adaptive_avg_pool2d(P[None, None].float(), 192)[:, 0]; m = None if M is None else (F.adaptive_avg_pool2d(M[None, None].float(), 192)[:, 0] > 0.5)
    S, _, _ = band_norm_b(x, m); S = (S - S.mean()) * W; p = torch.fft.rfft2(S).abs() ** 2; tot = (p * (RAD >= 1)).sum().clamp(min=1e-9)
    return ((p * (RAD > 12)).sum() - (p * ((RAD >= 2) & (RAD <= 12))).sum()) / tot
