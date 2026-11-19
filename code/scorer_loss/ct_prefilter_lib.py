"""CT fibre filters shared by ct_prefilter.py / wtrain_*.py (see ct_prefilter.py for the definitions)."""
import sys, numpy as np, cv2
sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/scoring_eval/hw/weave")
import weave_index as WI, notch as NT
def filt_plane(x, kind, tilt, pitch=9.6):
    x = x.astype(np.float32)
    if kind == "none": return x
    if kind.startswith("low"): return cv2.GaussianBlur(x, (0, 0), float(kind[3:]), borderType=cv2.BORDER_REFLECT)
    if kind == "ridge": g = NT.ring_gain(x, pitch, tilt=tilt)[0]; return NT.apply_notch(x, pitch, g, tilt=tilt)[0]
    nr = 512; f_mm = np.arange(nr) / 512 * 1000 / pitch; g = 1 - np.clip((f_mm - 4) / 2.0, 0, 1)
    return NT.apply_notch(x, pitch, g, tilt=tilt + (45.0 if kind == "ridge45" else 0.0))[0]
def filt_ct(ct, kind, tilt=2.0, pitch=9.6):
    if kind == "none": return ct
    return np.stack([np.clip(np.round(filt_plane(ct[..., j], kind, tilt, pitch)), 0, 255).astype(np.uint8) for j in range(ct.shape[-1])], -1)
def ridge_auto(reg, pitch=9.36):
    """ridge filter with the fibre-axis tilt estimated from the middle plane (for frames whose axes are unknown)"""
    mid = reg[..., 8].astype(np.float32); tilt = WI.estimate_tilt(mid, pitch, T=512)[0] if mid.std() > 1 else 0.0; return filt_ct(reg, "ridge", tilt=tilt, pitch=pitch)
