"""Paired, outline-blind texture measurements on EduceLab fragments and Paris 4."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import cv2
import numpy as np
from scipy.ndimage import distance_transform_cdt
from scipy.spatial import cKDTree
import tifffile

from crackle_data import CACHE, OUT, PLANES, ROOT

SIZES = (25, 51, 103)
BLOCK = 384
PILOTS = ROOT / "outputs/scorer_loss"
REGIONS = ["pilot", *(f"pilot_r{i}" for i in range(2, 10))]


def reduced(im):
    h, w = np.array(im.shape) // 3
    return cv2.resize(im[:3*h, :3*w], (int(w), int(h)), interpolation=cv2.INTER_AREA)


def load_data(name):
    if name in ("1", "3"):
        path = CACHE / name
        ink, material, ir = [cv2.imread(str(path / f"{k}.png"), 0) for k in ("inklabels", "mask", "ir")]
        def entirely(a):
            h, w = np.array(a.shape) // 3
            return a[:3*h, :3*w].reshape(h, 3, w, 3).all(axis=(1, 3))
        pos = entirely((material == 255) & (ink == 255))
        neg = entirely((material == 255) & (ink == 0))
        ct = np.stack([reduced(tifffile.imread(path / f"{z:02}.tif")) for z in PLANES])
        return ct, pos, neg, reduced(ir)
    ct = np.load(PILOTS / name / "s1_ds4_16pl.npy", mmap_mode="r")
    ct = np.stack([ct[:, :, k] for k in (4, 6, 7, 8, 10)])
    with np.load(PILOTS / name / "s1_ds4_lab.npz") as label:
        valid = label["sup"] & (ct > 0).all(0)
        return ct, valid & label["ink"], valid & ~label["ink"], None


def difference_energy(a, b):
    return np.mean(np.minimum((a-b)**2, 12), axis=(-1,-2))


def describe(crops, mask, rng, *, all_sites=False):
    # All three measurements use exactly the same coordinates and shuffles. Only
    # the CT at eligible pixels is read. Derivatives never sample across a label edge.
    h = len(mask)
    yy, xx = np.nonzero(mask)
    idx = np.full(mask.shape, -1, np.int32)
    idx[yy, xx] = np.arange(len(yy))
    values = crops[..., yy, xx].astype(np.float32)  # site x depth x pixel
    plane = np.stack([np.ones(len(yy)), (yy-h//2)/h, (xx-h//2)/h]).astype("float32")
    residual = values - (values @ np.linalg.pinv(plane)) @ plane
    rms = np.maximum(np.sqrt((residual**2).mean(-1,keepdims=True)), 1e-4)
    v = residual / rms
    combo = v if all_sites else np.concatenate((v, v[...,rng.permutation(len(yy))]))
    distribution = np.stack([np.mean(np.clip(combo,-4,4)**p,axis=(-1,-2)) for p in (3,4)],axis=-1)
    fields = []
    # Axial and diagonal lags, no absolute fiber or stroke orientation.
    for lag in (1, 3, 6, 12, 24, 36, 48):
        if lag >= h//2:
            continue
        directions = []
        for dy, dx in ((0,lag),(lag,0),(lag,lag),(lag,-lag)):
            other_y, other_x = yy+dy, xx+dx
            inside = (other_y<h)&(other_x>=0)&(other_x<h)
            ii = np.flatnonzero(inside)
            jj = idx[other_y[ii],other_x[ii]]
            ok = np.flatnonzero(jj>=0)
            if len(ok) >= 12:
                use = ok if all_sites else rng.choice(ok, size=min(len(ok),256), replace=False)
                directions.append(difference_energy(combo[...,ii[use]],combo[...,jj[use]]))
        if directions:
            fields.extend((np.mean(directions,axis=0), np.ptp(directions,axis=0)))
        else:
            fields.extend((np.zeros(len(combo)),np.zeros(len(combo))))
    # A dark channel has brighter samples on opposite sides. Combine four
    # directions to summarize narrow valleys and locations with crossing valleys.
    for radius in (1, 3, 6):
        center = np.flatnonzero((yy>=radius)&(yy<h-radius)&(xx>=radius)&(xx<h-radius))
        ix = [idx[yy[center]+dy*radius, xx[center]+dx*radius]
              for dy,dx in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1))]
        keep = np.flatnonzero((np.stack(ix)>=0).all(0))
        if len(keep) < 12:
            fields.extend([np.zeros(len(combo))]*3)
            continue
        use = keep if all_sites else rng.choice(keep, size=min(len(keep),256), replace=False)
        mid = combo[...,center[use]]
        valleys = np.sort(np.stack([np.minimum(combo[...,a[use]],combo[...,b[use]])-mid
                                     for a,b in zip(ix[::2],ix[1::2])]),axis=0)
        fields.extend(((valleys[-1]>.5).mean((-1,-2)), (valleys[-2]>.5).mean((-1,-2)),
                       np.maximum(valleys[-1],0).mean((-1,-2))))
    all_texture = np.column_stack([distribution, *fields])
    sites=len(crops)
    result=dict(texture=all_texture[:sites], distribution=distribution[:sites], brightness=values.mean(-1))
    if not all_sites:
        result["shuffled"]=all_texture[sites:]
    return result


def crop(a, center, r):
    y, x = center
    return a[..., y-r:y+r+1, x-r:x+r+1]


def sample(name):
    cv2.setNumThreads(1)
    ct, pos, neg, ir = load_data(name)
    # One working-pixel erosion even after the strict native-pixel label gate.
    core = distance_transform_cdt(pos,metric="chessboard")
    bare = distance_transform_cdt(neg,metric="chessboard")
    plane = ct[2].astype("float32")
    # CT-only proxy to deliberately include fissured bare controls.
    smooth = cv2.GaussianBlur(plane,(0,0),1.2)
    valley = np.maximum(cv2.GaussianBlur(smooth,(0,0),3) - smooth,0)
    ridge = cv2.integral(valley)
    rows = []
    yk = None
    if name == "3":
        corners = np.asarray(json.loads((OUT/"registration.json").read_text())["yk"]["corners_native_xy"])
        yk = (corners.min(0),corners.max(0))
    for size in SIZES:
        radius = size//2
        stride = 9
        for by, y0 in enumerate(range(0,len(pos),BLOCK)):
            for bx, x0 in enumerate(range(0,pos.shape[1],BLOCK)):
                y1, x1 = min(y0+BLOCK,len(pos)), min(x0+BLOCK,pos.shape[1])
                if min(y1-y0,x1-x0) < size:
                    continue
                grid = np.mgrid[y0+radius:y1-radius:stride,x0+radius:x1-radius:stride].reshape(2,-1).T
                if not len(grid):
                    continue
                yy, xx = grid.T
                bg = grid[bare[yy,xx] >= radius+2]
                fg = grid[core[yy,xx] >= 4]
                if not len(bg) or not len(fg):
                    continue
                rng = np.random.default_rng([2131,size,by,bx])
                tree = cKDTree(bg)
                # Score selection only touches the candidate bare region.
                y,x = bg.T
                strength = ridge[y+radius+1,x+radius+1]-ridge[y-radius,x+radius+1]-ridge[y+radius+1,x-radius]+ridge[y-radius,x-radius]
                strict = core[fg[:,0],fg[:,1]] >= radius+2
                # Sample a fixed number from each stratum. Draw additional
                # named-example sites separately from the fragment-wide endpoint.
                subsets = [(np.flatnonzero(strict),6,False),(np.flatnonzero(~strict),10,False)]
                if yk is not None:
                    xy = 3*fg[:,::-1]+1
                    subsets.append((np.flatnonzero(((xy>=yk[0])&(xy<=yk[1])).all(1)),14,True))
                for sites, limit, special in subsets:
                    used = 0
                    for j in rng.permutation(sites):
                        center = fg[j]
                        mask = crop(core,center,radius)>=2
                        if mask.mean()<.25:
                            continue
                        choices = tree.query_ball_point(center, 250)
                        if not choices:
                            continue
                        # Use the nearest ordinary control and the strongest ridge
                        # response among up to the 32 nearest admissible controls.
                        distance = np.linalg.norm(bg[choices]-center,axis=1)
                        nearby = np.array(choices)[np.argsort(distance,kind="stable")[:32]]
                        a,b = bg[nearby[0]],bg[nearby[np.argmax(strength[nearby])]]
                        locations = np.array([center,a,b])
                        crops = np.stack([crop(ct,loc,radius) for loc in locations])
                        row = dict(name=name, size=size, block=[by,bx], named=special, pure=bool(mask.all()),
                                   fraction=float(mask.mean()), yx=locations.tolist(),
                                   features={k:v.tolist() for k,v in describe(crops,mask,rng).items()})
                        if ir is not None:
                            row["ir_dark"] = [-float(crop(ir,c,radius)[mask].mean()) for c in locations]
                        rows.append(row)
                        used += 1
                        if used == limit:
                            break
    OUT.mkdir(parents=True,exist_ok=True)
    tmp = OUT / f"{name}.part"
    tmp.write_text(json.dumps(rows,separators=(",",":")))
    tmp.replace(OUT / f"{name}.json")
    print(name,len(rows),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names",nargs="*",default=["1","3",*REGIONS])
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(sample,args.names))
