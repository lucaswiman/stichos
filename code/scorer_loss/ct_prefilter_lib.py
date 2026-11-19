"""CT fibre filters shared by ct_prefilter.py / wtrain_*.py (see ct_prefilter.py for the definitions)."""
import sys, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/weave")
import weave_index as WI, notch as NT
def filt_plane(x, kind, tilt, pitch=9.6):
    x = x.astype(np.float32)
    if kind == "none": return x
    if kind.startswith("low"): return cv2.GaussianBlur(x, (0, 0), float(kind[3:]), borderType=cv2.BORDER_REFLECT)
    if kind.startswith("high"): return x - cv2.GaussianBlur(x, (0, 0), float(kind[4:]), borderType=cv2.BORDER_REFLECT) + float(x.mean())   # remove everything coarser than about 6 sigma (the weave lattice at stroke scale); keep fine structure
    if kind == "ridge": g = NT.ring_gain(x, pitch, tilt=tilt)[0]; return NT.apply_notch(x, pitch, g, tilt=tilt)[0]
    nr = 512; f_mm = np.arange(nr) / 512 * 1000 / pitch; g = 1 - np.clip((f_mm - 4) / 2.0, 0, 1)
    return NT.apply_notch(x, pitch, g, tilt=tilt + (45.0 if kind == "ridge45" else 0.0))[0]
def filt_ct(ct, kind, tilt=2.0, pitch=9.6):
    if kind == "none": return ct
    return np.stack([np.clip(np.round(filt_plane(ct[..., j], kind, tilt, pitch)), 0, 255).astype(np.uint8) for j in range(ct.shape[-1])], -1)
def fibre_tilt(img, pitch=9.36, band=(10.0, 25.0)):
    """Angle (0-90 degrees) of the fibre-axis pair: the direction, folded mod 90, with the most power at fibre-scale frequencies.
    Searches the whole range, because flattened segments of other scrolls are not aligned with the image axes (on the other-scroll
    training tiles 38% have their strongest axis more than 8 degrees away). Returns (tilt, peak / median contrast)."""
    T = 512 if min(img.shape) >= 512 else 256; S = WI.spectrum(img, T)[0]; f = np.fft.fftfreq(T); fx, fy = np.meshgrid(f, f); r = np.hypot(fx, fy) * 1000 / pitch
    a = np.degrees(np.arctan2(fy, fx)) % 90; m = (r >= band[0]) & (r <= band[1]); idx = np.minimum(a[m].astype(int), 89)
    p = np.bincount(idx, S[m], minlength=90) / np.maximum(np.bincount(idx, minlength=90), 1); ps = np.convolve(np.concatenate([p[-2:], p, p[:2]]), np.ones(5) / 5, "valid")
    k = int(np.argmax(ps)); return float(k) + 0.5, float(ps[k] / np.median(ps))
def ridge_auto(reg, pitch=9.36):
    """ridge filter with the fibre-axis angle estimated from the middle plane over the full 0-90 degree range"""
    mid = reg[..., 8].astype(np.float32); tilt = fibre_tilt(mid, pitch)[0] if mid.std() > 1 else 0.0; return filt_ct(reg, "ridge", tilt=tilt, pitch=pitch)
