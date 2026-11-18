"""Blind-judge tiles. Singles 640x640, pairs 1286x640; per-side stretch 1..99.5 percentile; random side; same random mirror on both sides.
Keys go to outputs/scorer_loss/pairs_key/<round>/key.json, tiles to outputs/scorer_loss/pairs/<round>/tiles/NNN.png."""
import os, json, numpy as np, cv2
R = "/home/lucaswiman/personal/scrollprize"; OUT = f"{R}/outputs/scorer_loss"

def render(a):
    a = np.asarray(a, np.float32); lo, hi = np.percentile(a, [1, 99.5]); a = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.resize(a, (640, 640), interpolation=cv2.INTER_CUBIC if a.shape[0] < 640 else cv2.INTER_AREA)

def single_img(P, rng):
    img = render(P); mir = bool(rng.random() < 0.5); return (img[:, ::-1] if mir else img), dict(mirrored=mir)

def pair_img(A, B, rng):
    """A = item named 'A' in key; side random."""
    a_left = bool(rng.random() < 0.5); mir = bool(rng.random() < 0.5); L, Rr = (render(A), render(B)) if a_left else (render(B), render(A))
    if mir: L, Rr = L[:, ::-1], Rr[:, ::-1]
    return np.hstack([L, np.full((640, 6), 128, np.uint8), Rr]), dict(A_side="left" if a_left else "right", mirrored=mir)

NOTE_S = """Each image is a single 640x640 grayscale map covering about 1 cm x 1 cm of papyrus surface, produced by an ink-detection algorithm
(white = predicted ink). One letter is about 3.4 mm tall, i.e. roughly 200 px in the image. Rate legibility on the 0-3 rubric."""
NOTE_P = """Each image shows two 640x640 grayscale maps side by side (divider in the middle), each covering about 1 cm x 1 cm of papyrus surface,
produced by ink-detection algorithms (white = predicted ink). One letter is about 3.4 mm tall, i.e. roughly 200 px in one panel.
Both panels show the same region (or comparable regions). Decide which side is more legible as handwriting/letters."""

def cut_round(rnd, items, note, seed=0):
    """items: list of dict(set=..., single=P) or dict(set=..., A=P, B=P, ...meta). Shuffled, numbered, written. returns key."""
    rng = np.random.default_rng(seed); td = f"{OUT}/pairs/{rnd}/tiles"; kd = f"{OUT}/pairs_key/{rnd}"; os.makedirs(td, exist_ok=True); os.makedirs(kd, exist_ok=True)
    order = rng.permutation(len(items)); key = []
    for n, i in enumerate(order):
        it = items[i]
        if "single" in it: img, m = single_img(it["single"], rng)
        else: img, m = pair_img(it["A"], it["B"], rng)
        cv2.imwrite(f"{td}/{n:03d}.png", img); meta = {k: v for k, v in it.items() if k not in ("single", "A", "B")}
        key.append(dict(tile=f"{n:03d}", **meta, **m))
    json.dump(key, open(f"{kd}/key.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)); open(f"{OUT}/pairs/{rnd}/JUDGE_NOTE.txt", "w").write(note)
    return key
