"""Measure local CT texture at registered, homogeneous ink and bare-papyrus interiors."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, map_coordinates
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/paris_transfer"
OUT = ROOT / "outputs/foundation/ink_texture"


def surface_windows(cube, landmarks):
    # The released labels sit on a roughly four-native-voxel chart grid.
    axis = np.arange(45, dtype=np.float32) / 4
    uv = np.stack(np.meshgrid(axis, axis, indexing="ij"))
    def interpolate(points):
        return np.stack([map_coordinates(plane, uv, order=1) for plane in points.transpose(2,0,1)])
    normal = interpolate(landmarks[2] - landmarks[0])
    normal /= np.linalg.norm(normal, axis=0).clip(1e-6)
    for layer in landmarks:
        centre = interpolate(layer)
        volume = np.stack([map_coordinates(cube, centre + z * normal, order=1, mode="nearest")
                           for z in (-2,-1,0,1,2)])
        windows = np.lib.stride_tricks.sliding_window_view(volume,(9,9),axis=(-2,-1))[:,::4,::4]
        yield windows.transpose(1,2,0,3,4)


def features(cube, landmarks, rng):
    coords = np.linspace(-1, 1, 9, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    output = {name: [] for name in ("brightness","contrast","texture","combined","scrambled")}
    for windows in surface_windows(cube, landmarks):
        mean = windows.mean((-2,-1), keepdims=True)
        residual = windows - mean
        for coordinate in (yy,xx):
            slope = (windows * coordinate).sum((-2,-1),keepdims=True) / (coordinate**2).sum()
            residual = residual - slope * coordinate
        rms = np.sqrt((residual**2).mean((-2,-1)) + 1e-8)
        norm = residual / rms[...,None,None]
        summary = np.stack([np.abs(norm).mean((-3,-2,-1)), (norm**3).mean((-3,-2,-1)),
                            (norm**4).mean((-3,-2,-1))],axis=-1)
        contrast = np.concatenate([np.log(rms), summary],axis=-1)
        brightness = mean[...,0,0]
        perm = np.argsort(rng.random((*norm.shape[:2],1,81)), axis=-1)
        scrambled = np.take_along_axis(norm.reshape(*norm.shape[:3],81),perm,axis=-1).reshape(norm.shape)
        def spatial(a):
            terms = []
            for lag in (1,2,4):
                dx = ((a[...,lag:] - a[...,:-lag])**2).mean((-3,-2,-1))
                dy = ((a[...,lag:,:] - a[...,:-lag,:])**2).mean((-3,-2,-1))
                terms.append((dx + dy) / 2)
            gx = a[...,:-1,1:] - a[...,:-1,:-1]
            gy = a[...,1:,:-1] - a[...,:-1,:-1]
            ax, ay, cross = [v.mean((-3,-2,-1)) for v in (gx*gx, gy*gy, gx*gy)]
            terms.append(np.sqrt((ax-ay)**2 + 4*cross**2) / (ax+ay+1e-6))
            terms.append((a[...,1:,:,:]*a[...,:-1,:,:]).mean((-3,-2,-1)))
            return np.stack(terms,axis=-1)
        texture = np.concatenate([contrast,spatial(norm)],axis=-1)
        for key, data in (("brightness",brightness), ("contrast",contrast), ("texture",texture),
                          ("combined",np.concatenate([brightness,texture],axis=-1)),
                          ("scrambled",np.concatenate([contrast,spatial(scrambled)],axis=-1))):
            output[key].append(data)
    return {k:np.stack(v) for k,v in output.items()}


def labels(which):
    with np.load(DATA / f"{which}_truth.npz") as source:
        interior = [binary_erosion(source["known"] & (source["ink"] == val),
                                   structure=np.ones((1,3,3))) for val in (0,1)]
        y = np.where(interior[1], 1, np.where(interior[0],0,-1))
        return source["index"], y[:,1:-1,1:-1]


def fit(x, y, owners):
    # Give each marked window-class equal weight within each donor and class.
    known = y >= 0
    weight = np.zeros(y.shape, dtype=np.float64)
    for donor in np.unique(owners):
        for val in (0,1):
            keep = (owners == donor)[:,None,None] & (y == val)
            counts = keep.sum((1,2))
            weight += keep / counts.clip(1)[:,None,None] / (counts>0).sum()
    w = weight[known]
    w = w / w.sum() * len(owners)
    v = x[known].astype(np.float64)
    mean = np.average(v, weights=w, axis=0)
    scale = np.sqrt(np.average((v-mean)**2,weights=w,axis=0)).clip(1e-6)
    model = LogisticRegression(C=1., max_iter=500).fit((v-mean)/scale,y[known],sample_weight=w)
    coef = model.coef_[0]/scale
    return coef, model.intercept_[0]-mean@coef


def auc(scores, labels, weights):
    keep = labels >= 0
    y = labels[keep]
    owner = np.broadcast_to(np.arange(len(keep))[:,None,None],keep.shape)[keep]
    order = np.argsort(scores[keep],kind="stable")
    groups = np.r_[0,np.flatnonzero(np.diff(scores[keep][order]))+1]
    parts = []
    for draw in np.array_split(weights,10):
        by_site = draw[:,owner[order]]
        p = np.add.reduceat(by_site*y[order],groups,axis=1)
        n = np.add.reduceat(by_site*(1-y[order]),groups,axis=1)
        den = n.sum(1) * p.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            parts.append((p*(n.cumsum(1)-.5*n)).sum(1)/den)
    return np.concatenate(parts)


def plot_examples(raw, points, indices, labels, windings):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    pairs = []
    for winding in np.unique(windings):
        candidates = np.flatnonzero(windings==winding)
        counts = [np.sum(labels[candidates]==v,axis=(1,2)) for v in (0,1)]
        j = candidates[np.minimum(*counts).argmax()]
        ink, blank = [np.argwhere(labels[j]==v) for v in (1,0)]
        distances = ((ink[:,None]-blank[None])**2).sum(-1)
        a,b = np.unravel_index(np.argmin(distances),distances.shape)
        windows = list(surface_windows(raw[indices[j]].astype(np.float32),points[indices[j]]))[1]
        pairs.append((winding,indices[j],[windows[tuple(loc)][2] for loc in (ink[a],blank[b])]))
    lo,hi = np.percentile([imgs for _,_,imgs in pairs],[1,99])
    fig,axes = plt.subplots(len(pairs),2,figsize=(4.3,4.7))
    for row,(w,ix,imgs) in enumerate(pairs):
        for col,img in enumerate(imgs):
            ax = axes[row,col]
            ax.imshow(img,interpolation="nearest",cmap="gray",vmin=lo,vmax=hi)
            ax.set_xticks([])
            ax.set_yticks([])
            if row==0:
                ax.set_title(("Marked ink","Marked bare papyrus")[col],fontsize=11)
        axes[row,0].set_ylabel(f"{w.split('_')[-1]} · region {ix}",fontsize=10)
    fig.suptitle("Paris 4 · surface CT interiors",fontsize=14)
    fig.text(.5,.04,"9 × 9 samples per patch · ~19 µm across\nShared CT intensity scale",ha="center",fontsize=9)
    fig.subplots_adjust(left=.16,right=.97,bottom=.15,top=.85,hspace=.10,wspace=.09)
    fig.savefig(OUT/"interiors.png",dpi=170,bbox_inches="tight")
    plt.close(fig)


def main():
    raw = np.load(DATA / "ct.npy",mmap_mode="r")
    pts = np.load(DATA / "regions.npz")["points"]
    plan = json.loads((DATA / "plan.json").read_text())
    rows = plan["rows"]
    rng = np.random.default_rng(3019)
    maps = {}
    for cube,landmarks in zip(raw,pts):
        for name,arr in features(cube.astype(np.float32),landmarks,rng).items():
            maps.setdefault(name,[]).append(arr)
    di, dy = labels("donor")
    donor = np.array([rows[i]["object"] for i in di])
    idx, y = labels("target")
    mesh = np.array([rows[i]["cohort"] for i in idx])
    lookup = {(r["pair"],int(np.sign(r["shift_yx"][1]))):i for i,r in enumerate(rows) if r["role"]=="shifted"}
    shifted = [[lookup[int(i),s] for i in idx] for s in (-1,1)]
    models, leave_out = {}, {}
    for k,arr in maps.items():
        x = np.stack(arr)
        coef, b = fit(x[di,1],dy,donor)
        models[k] = x @ coef + b
        leave_out[k] = {}
        for name in np.unique(donor):
            test = donor==name
            coef,b = fit(x[di[~test],1],dy[~test],donor[~test])
            scores = x[di[test],1]@coef+b
            known = dy[test]>=0
            leave_out[k][name] = roc_auc_score(dy[test][known],scores[known])
    result = dict(donor_holdout_auc=leave_out,targets={})
    for name in ("pooled",*np.unique(mesh)):
        take = np.ones(len(idx),bool) if name=="pooled" else mesh==name
        target, winding = y[take],mesh[take]
        mixed = (target==0).any((1,2)) & (target==1).any((1,2))
        weights = np.zeros((501,len(target)),dtype=int)
        weights[0] = 1
        rng = np.random.default_rng(706)
        for w in np.unique(winding):
            sites = np.flatnonzero(winding==w)
            weights[1:,sites] = rng.multinomial(len(sites),np.full(len(sites),1/len(sites)),500)
        entry = dict(ink=int((target==1).sum()), background=int((target==0).sum()), windows=len(target),
                     mixed_windows=int(mixed.sum()), models={}, contrasts={})
        draws = {}
        def describe(d):
            return [float(d[0]),*np.nanquantile(d[1:],[.025,.975]).tolist()]
        for k,score in models.items():
            p = score[idx[take],1]
            v = auc(p,target,weights)
            np.testing.assert_allclose(v[0],roc_auc_score(target[target>=0],p[target>=0]),atol=1e-12)
            draws[k] = v
            local = [roc_auc_score(l[l>=0],m[l>=0]) for m,l in zip(p[mixed],target[mixed])]
            shifted_auc = np.mean([auc(score[s,1][take],target,weights) for s in shifted],axis=0)
            entry["models"][k] = dict(auc=describe(v),shifted_auc=describe(shifted_auc),
                aligned_minus_shifted=describe(v-shifted_auc),within_mixed=float(np.mean(local)),
                offset_auc=[float(roc_auc_score(target[target>=0],score[idx[take],j][target>=0])) for j in (0,2)])
        for a,b in (("texture","brightness"),("combined","brightness"),("texture","contrast"),("texture","scrambled")):
            entry["contrasts"][a+"_minus_"+b] = describe(draws[a]-draws[b])
        result["targets"][name] = entry
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    plot_examples(raw,pts,idx,y,mesh)


if __name__ == "__main__":
    main()
