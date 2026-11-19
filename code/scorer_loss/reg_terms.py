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

def tv_term(P, Ps):
    """Total variation of the frame's map (mean absolute difference between neighbouring pixels, 9.6 um/px), relative to the starting map's.
    The edge-preserving cousin of a blur penalty: it charges for speckle and haze, not for a clean stroke edge. 1.0 at the start."""
    tv = lambda x: (x[1:] - x[:-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean()
    return tv(P) / tv(Ps).clamp(min=1e-6)
def fib_term(P, Ps, pitch_um=9.6, band=(15.0, 25.0)):
    """Share of the frame map's variance at fibre-scale periods (40-67 um), relative to the starting map's share. Strokes do not reach this
    scale (the standard Scroll 1 map has ~0.001% there, weak maps ~0.5%). 1.0 at the start."""
    def share(x):
        x = x.float() - x.float().mean(); p = torch.fft.rfft2(x).abs() ** 2; fy = torch.fft.fftfreq(x.shape[0], device=x.device)[:, None]; fx = torch.fft.rfftfreq(x.shape[1], device=x.device)[None]
        r = torch.sqrt(fy ** 2 + fx ** 2) * 1000 / pitch_um; return (p * ((r >= band[0]) & (r <= band[1]))).sum() / p.sum().clamp(min=1e-12)
    return share(P) / share(Ps).clamp(min=1e-9)
