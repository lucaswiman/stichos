"""Follow-up (user point): fibres are much finer than strokes, so look only at fibre-scale periods and at narrow, long-line ridges.
For each map: axis-aligned excess (index W) and the band's share of total map variance, in bands of decreasing period, with a +-5 and a
+-1.5 degree wedge (long straight lines give a thin ridge)."""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weave_index as WI
R = "/home/lucaswiman/personal/scrollprize"; S = f"{R}/outputs/scorer_loss"
BANDS = [((2, 6), "170-500 um (stroke edges)"), ((6, 15), "67-170 um"), ((15, 25), "40-67 um (fibre scale)"), ((25, 40), "25-40 um")]
def row(name, img, tilt=0.0):
    Sp = WI.spectrum(img)[0]; tot = Sp.sum(); cells = []
    for band, _ in BANDS:
        w5 = WI.weave_index(img, tilt=tilt, S=Sp, band=band, hw=5.0); w15 = WI.weave_index(img, tilt=tilt, S=Sp, band=band, hw=1.5); share = (WI.get_mask(WI.T0, 9.6, tilt=tilt, band=band, hw=5.0)[1] * Sp).sum() / tot
        cells.append(f"{w5:.3f} / {w15:.3f} / {100*share:.3f}%")
    print(f"| {name} | " + " | ".join(cells) + " |", flush=True)
print("Each cell: axis-aligned excess with a +-5 degree wedge / with a +-1.5 degree wedge / share of the map's total variance in that band"); print("| map | " + " | ".join(n for _, n in BANDS) + " |"); print("|---|" + "---|" * len(BANDS))
ct = np.load(f"{S}/pilot/s1_ds4_16pl.npy", mmap_mode="r"); row("CT plane 8, region 1", np.asarray(ct[:, :, 8]).astype(np.float32) / 255, tilt=1.5)
canon = cv2.resize(cv2.imread(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png", 0), (3072, 3072), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; row("standard model", canon)
for run, k, n in (("none", 0, "weak model, before"), ("oracle_s0", 100, "after real labels"), ("pl_s1", 100, "after pseudo-labels"), ("i5_s1", 100, "after Idea 5 gradient (good seed)"), ("i5_s1_cons", 100, "after Idea 5 + coarse agreement"), ("i5_s3", 100, "collapsed seed"), ("d3_s1", 100, "earlier scorer's gradient (streaks)"), ("ent_s0", 100, "entropy loss (collapsed)")):
    row(n, np.load(f"{S}/A2/{run}/map{k:03d}.npy").astype(np.float32))
