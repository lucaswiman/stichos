"""Weave index (numpy). See RESULTS.md for the definition.
  S(f) = tile-averaged (Hann, mean-removed) power spectrum of the map, T x T tiles, step T/2.
  band  : r_lo <= |f| <= r_hi  (cycles/mm; converted to cycles/px with the pixel pitch)
  wedge : band pixels within +-hw degrees of the two fibre axes (tilt, tilt+90)
  off   : band pixels >= 15 degrees from both axes
  W = sum_band [ 1_wedge - (n_wedge(ring)/n_off(ring)) 1_off ] S  /  sum_band S     (rings = integer radius in freq pixels)
  = share of band power that is in excess of the ring-matched off-axis level, within the axis wedges. 0 for isotropic; <0 if anisotropy is elsewhere.
"""
import numpy as np
BAND = (6.0, 25.0); HW = 5.0; OFF = 15.0; T0 = 512
def wmask(T, pitch_um, band=BAND, hw=HW, tilt=0.0, off=OFF, which="both"):
    f = np.fft.fftfreq(T); fx, fy = np.meshgrid(f, f); r = np.hypot(fx, fy); ang = np.degrees(np.arctan2(fy, fx))
    rl, rh = band[0] * pitch_um / 1000, band[1] * pitch_um / 1000; inb = (r >= rl) & (r <= rh)
    d = np.abs(((ang - tilt + 45) % 90) - 45)                     # distance to nearest axis (tilt, tilt+90), 0..45
    if which != "both":                                             # 'x': axis near fx (angle tilt) ; 'y': near fy
        dd = np.abs(((ang - tilt + 90) % 180) - 90) if which == "x" else np.abs(((ang - tilt - 90 + 90) % 180) - 90); d = dd
    wedge = inb & (d <= hw); offm = inb & (np.minimum(d, 45) >= off) if which == "both" else inb & (d >= off)
    ring = np.round(r * T).astype(int); nr = ring.max() + 1
    na = np.bincount(ring[wedge], minlength=nr).astype(float); no = np.bincount(ring[offm], minlength=nr).astype(float)
    ratio = np.where(no > 0, na / np.maximum(no, 1), 0)
    w = np.zeros((T, T)); w[wedge] = 1.0; w[offm] = -ratio[ring[offm]]
    return w, inb.astype(float), wedge, offm, r, ang
_C = {}
def get_mask(T, pitch, **k):
    key = (T, round(pitch, 3), tuple(sorted(k.items())))
    if key not in _C: _C[key] = wmask(T, pitch, **k)
    return _C[key]
def spectrum(img, T=T0, step=None):
    """tile-summed power spectrum (unshifted fft2 layout) and number of tiles."""
    step = step or T // 2; H, W = img.shape; w = np.outer(np.hanning(T), np.hanning(T)).astype(np.float32); acc = np.zeros((T, T)); n = 0
    for y in range(0, H - T + 1, step):
        for x in range(0, W - T + 1, step):
            t = img[y:y + T, x:x + T].astype(np.float32); t = (t - t.mean()) * w; acc += np.abs(np.fft.fft2(t)) ** 2; n += 1
    return acc, n
def weave_index(img, pitch=9.6, T=T0, step=None, tilt=0.0, S=None, **k):
    S = spectrum(img, T, step)[0] if S is None else S; w, b = get_mask(T, pitch, tilt=tilt, **k)[:2]
    tot = (b * S).sum(); return float((w * S).sum() / max(tot, 1e-20))
def ridge_ratio(img, pitch=9.6, T=T0, S=None, tilt=0.0):
    S = spectrum(img, T)[0] if S is None else S; _, _, wd, of, r, a = get_mask(T, pitch, tilt=tilt); return float(S[wd].mean() / S[of].mean())
def estimate_tilt(img, pitch=9.6, T=T0, S=None, rng=np.arange(-8, 8.1, 1.0)):
    """map-only axis estimate: tilt of the axis pair that maximises the index"""
    S = spectrum(img, T)[0] if S is None else S; v = [weave_index(img, pitch, T, tilt=t, S=S) for t in rng]; return float(rng[int(np.argmax(v))]), float(max(v))
