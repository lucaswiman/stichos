"""Fourier-domain ridge notch: suppress the two axis wedges (+-5 deg, cosine taper to 8 deg) down to the ring-matched off-axis level, r >= 6 cyc/mm (taper from 4)."""
import numpy as np
from weave_index import spectrum, get_mask
def ring_gain(img, pitch, T=512, tilt=0.0, smooth=2):
    S, _ = spectrum(img, T); _, _, wd, of, r, a = get_mask(T, pitch, band=(0.0, 1000 * 0.5 / pitch * 1.5), tilt=tilt)   # whole radial range
    ring = np.round(r * T).astype(int); nr = ring.max() + 1
    pa = np.bincount(ring[wd], S[wd], minlength=nr) / np.maximum(np.bincount(ring[wd], minlength=nr), 1)
    po = np.bincount(ring[of], S[of], minlength=nr) / np.maximum(np.bincount(ring[of], minlength=nr), 1)
    k = np.ones(2 * smooth + 1) / (2 * smooth + 1); pa_s = np.convolve(pa, k, "same"); po_s = np.convolve(po, k, "same")
    g = np.where(pa_s > 0, np.sqrt(np.minimum(1.0, po_s / np.maximum(pa_s, 1e-30))), 1.0)
    f_mm = np.arange(nr) / T * 1000 / pitch; lo = np.clip((f_mm - 4) / 2.0, 0, 1)            # ramp 4..6 cyc/mm
    return 1 - lo * (1 - g), g
def apply_notch(img, pitch, gain_ring, tilt=0.0, T=512, pad=96, hw=5.0, taper=3.0):
    H, W = img.shape; mu = img.mean(); x = np.pad(img.astype(np.float32) - mu, pad, mode="reflect"); F = np.fft.fft2(x); h, w = x.shape
    fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]; r = np.hypot(fx, fy); ang = np.degrees(np.arctan2(fy, fx))
    d = np.abs(((ang - tilt + 45) % 90) - 45); A = np.where(d <= hw, 1.0, np.where(d >= hw + taper, 0.0, 0.5 * (1 + np.cos(np.pi * (d - hw) / taper))))
    ring = np.minimum(np.round(r * T).astype(int), len(gain_ring) - 1); G = 1 - (1 - gain_ring[ring]) * A
    y = np.fft.ifft2(F * G).real[pad:pad + H, pad:pad + W] + mu; E = float((np.abs(F * (1 - G)) ** 2).sum() / max((np.abs(F) ** 2).sum() - abs(F[0, 0]) ** 2, 1e-20))
    return y.astype(np.float32), E, F
def blur_matching(F, E_target, shape_hw, pad=96, img=None):
    h, w = F.shape; fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]; f2 = fx ** 2 + fy ** 2; P = np.abs(F) ** 2; P[0, 0] = 0; tot = P.sum()
    lo, hi = 0.0, 20.0
    for _ in range(40):
        s = (lo + hi) / 2; E = (((1 - np.exp(-2 * np.pi ** 2 * s * s * f2)) ** 2) * P).sum() / tot
        lo, hi = (s, hi) if E < E_target else (lo, s)
    return (lo + hi) / 2
def gblur(img, sigma):
    import cv2
    return cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REFLECT) if sigma > 0 else img
