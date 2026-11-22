"""Stage native-coordinate 3D CT training cubes, registered scan pairs and weak ink targets."""
import argparse
import hashlib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numcodecs
import numpy as np
import requests
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/foundation_cubes"
OUT = ROOT / "outputs/foundation"
CAT = ROOT / "data/oda_metadata_20261119/metadata.json"
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
EXCLUDE = ("PHerc0841", "PHerc1447", "PHerc1451")
SIDE = 48


def rng_for(name):
    return np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:12], 16))


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        np.savez(f, **arrays)
    Path(f.name).replace(path)


def session():
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=0.4,
                                                      status_forcelist=(429, 500, 502, 503, 504))))
    return s


def origin(v):
    kinds = [d for d in v.get("data") or [] if d["type"] == "ome-zarr"]
    for d in kinds:
        for o in d["origins"]:
            if any(a["url"] == "s3://vesuvius-challenge-open-data" for a in o["access_roots"]):
                return o["path"].strip("/")
    return None


class Grid:
    def __init__(self, folder, remote=None):
        self.folder = Path(folder)
        self.url = BUCKET + remote + "/" if remote else None
        self.http = session()
        raw = self.read(".zarray")
        if raw is None:
            raise ValueError(f"No grid metadata at {folder}")
        meta = json.loads(raw)
        self.shape = np.array(meta["shape"])
        self.chunks = np.array(meta["chunks"])
        self.codec = numcodecs.get_codec(meta["compressor"]) if meta["compressor"] else None
        self.dtype = np.dtype(meta["dtype"])
        if len(self.shape) != 3 or meta["order"] != "C" or self.dtype != np.uint8 or meta.get("filters"):
            raise ValueError(f"Unsupported CT grid at {folder}")

    def read(self, key):
        path = self.folder / key
        if path.exists():
            return path.read_bytes()
        if not self.url:
            return None
        r = self.http.get(self.url + key, timeout=30)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(r.content)
        Path(f.name).replace(path)
        return r.content

    def chunk(self, key):
        raw = self.read("/".join(map(str, key)))
        if raw is None:
            return None
        if self.codec:
            raw = self.codec.decode(raw)
        return np.frombuffer(raw, self.dtype).reshape(self.chunks)

    def box(self, lo, hi):
        lo, hi = np.asarray(lo), np.asarray(hi)
        if np.any(lo < 0) or np.any(hi > self.shape):
            return None
        out = np.empty(hi - lo, self.dtype)
        for key in itertools.product(*(range(a, b + 1) for a, b in zip(lo//self.chunks, (hi-1)//self.chunks))):
            c = self.chunk(key)
            if c is None:
                return None
            org = np.array(key) * self.chunks
            a, b = np.maximum(org, lo), np.minimum(org+self.chunks, hi)
            out[tuple(slice(u,v) for u,v in zip(a-lo,b-lo))] = c[tuple(slice(u,v) for u,v in zip(a-org,b-org))]
        return out


def grid(v, level):
    path = origin(v)
    return Grid(DATA / "cache" / path / str(level), path + "/" + str(level))


def chosen_volume(section):
    candidates = []
    for v in section["volumes"].values():
        pitch = v["properties"].get("pixel_size_um")
        if not pitch or not origin(v):
            continue
        level = max(0, round(np.log2(9.6 / pitch)))
        effective = pitch * 2**level
        if 7 <= effective <= 12:
            candidates.append((abs(np.log(effective/9.6)), level, v["id"], v, effective))
    if not candidates:
        return None
    _, level, _, volume, effective = min(candidates, key=lambda r:r[:3])
    return volume, level, effective


def corpus(item):
    name, section = item
    dest = DATA / "corpus" / (name + ".npz")
    if dest.exists():
        with np.load(dest) as f:
            return name, len(f["ct"]), str(f["volume"])
    choice = chosen_volume(section)
    if choice is None:
        return name, 0, "no eligible calibrated grid"
    volume, level, pitch = choice
    g = grid(volume, level)
    n = (g.shape-1)//g.chunks
    rng = rng_for(name)
    cubes, keys, centers = [], [], []
    used = set()
    side = round(SIDE*9.6/pitch)
    for _ in range(90):
        key = tuple(np.minimum(n-1, (n*rng.uniform([.08,.2,.2],[.92,.8,.8])).astype(int)))
        if key in used:
            continue
        used.add(key)
        c = g.chunk(key)
        if c is None:
            continue
        accepted = 0
        for octant in itertools.product(*[(0,h//2) for h in c.shape]):
            if min(c.shape)//2 < side:
                break
            start = np.array(octant) + rng.integers(0, min(c.shape)//2-side+1, size=3)
            cut = c[tuple(slice(x,x+side) for x in start)]
            if (cut>0).mean()<.95 or np.std(cut)<2:
                continue
            if side != SIDE:
                # Blur before reducing physically finer inputs.
                work = ndimage.gaussian_filter(cut.astype(np.float32), max(0,(side/SIDE-1)/2))
                cut = np.rint(ndimage.zoom(work, SIDE/side, order=1)).astype(np.uint8)
            cubes.append(cut.copy())
            keys.append(key)
            centers.append(np.array(key)*g.chunks+start+side//2)
            accepted += 1
        if len(set(keys)) >= 12:
            break
    if cubes:
        save_npz(dest, ct=np.stack(cubes), keys=np.array(keys), centers=np.array(centers), pitch=pitch,
                 volume=volume["id"], level=level)
    print(name, len(cubes), "cubes from", len(set(keys)), "chunks", flush=True)
    return name, len(cubes), volume["id"]


def run_corpus(cat):
    rows=[(s,v) for s,v in sorted(cat.items()) if v["sample"]["properties"].get("type")=="scroll"
          and not s.startswith(EXCLUDE)]
    with ThreadPoolExecutor(8) as pool:
        counts=list(pool.map(corpus,rows))
    (OUT/"cube_inventory.json").write_text(json.dumps(counts,indent=2))


def correlation(a,b):
    av, bv = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if av.std()<1e-7 or bv.std()<1e-7:
        return 0.
    return float(np.corrcoef(av,bv)[0,1])


def structural(a):
    return ndimage.gaussian_filter(a.astype(np.float32),1)-ndimage.gaussian_filter(a.astype(np.float32),4)


def align_pair(a,b):
    # Estimate a translation from the top slab, test it on the disjoint bottom slab.
    # Axis order is z,y,x. Only integer shifts are used at this physical scale.
    aa,bb=structural(a),structural(b)
    halves=[np.s_[4:24,4:-4,4:-4],np.s_[-24:-4,4:-4,4:-4]]
    shifts=[np.rint(phase_cross_correlation(aa[h],bb[h],normalization=None)[0]).astype(int) for h in halves]
    delta=shifts[0]
    shifted=ndimage.shift(bb,delta,order=0,mode="nearest",prefilter=False)
    h=halves[1]
    cc=correlation(aa[h],shifted[h])
    return delta,cc,np.linalg.norm(delta-shifts[1])


def paired(cat):
    sec=cat["PHercParis4"]
    base="20260323153942"
    other="20260411134726"
    a=grid(sec["volumes"][base],2)
    b=grid(sec["volumes"][other],1)
    edges=next(e["transforms"] for e in sec["sample"]["properties"]["volume_transforms"] if e["from_volume_id"]==base)
    matrix=np.array(next(e["matrix"] for e in edges if e["to_volume_id"]==other))
    rng=rng_for("Paris4 repeat acquisition")
    ct, target, detail, native, coords, quality=[],[],[],[],[],[]
    # Use 58^3 with a border, sampling the original 78 keV volume at twice the resolution.
    size=60
    off=np.moveaxis(np.indices((size*2,)*3,dtype=np.float32),0,-1).reshape(-1,3)
    for it in range(240):
        ctr=(a.shape*rng.uniform([.08,.2,.2],[.92,.8,.8])).astype(int)
        start=ctr-size//2
        p=a.box(start,start+size)
        if p is None or (p>0).mean()<.98 or p.std()<2:
            continue
        # Output 4.8 µm voxel centres in 137-keV L0 and then mapped 78-keV L1 xyz.
        physical=(start*4 + (off*2+.5))[:,::-1]
        pts=((physical@matrix[:,:3].T+matrix[:,3]-.5)/2)[:,::-1]
        lo=np.floor(pts.min(0)).astype(int)
        hi=np.ceil(pts.max(0)).astype(int)+1
        raw=b.box(lo,hi)
        if raw is None:
            continue
        fine=ndimage.map_coordinates(raw,(pts-lo).T,order=1,prefilter=False).reshape((size*2,)*3)
        if (fine>0).mean()<.98:
            continue
        grouped=fine.reshape(size,2,size,2,size,2)
        t=grouped.mean((1,3,5))
        edgestr=grouped.std((1,3,5))
        delta,cc,dist=align_pair(p,t)
        passed=bool(cc>=.35 and np.linalg.norm(delta)<=4 and dist<=2)
        quality.append(dict(center=ctr.tolist(),shift=delta.tolist(),test_cc=cc,split_residual_vox=float(dist),passed=passed))
        if passed:
            sub=np.s_[6:-6,6:-6,6:-6]
            ct.append(p[sub].copy())
            target.append(np.rint(ndimage.shift(t,delta,order=0)[sub]).astype(np.uint8))
            detail.append(ndimage.shift(edgestr,delta,order=0)[sub].astype(np.float16))
            native.append(ndimage.shift(fine,2*delta,order=0,prefilter=False)[12:-12,12:-12,12:-12].copy())
            coords.append(ctr)
        if len(quality)%8==0:
            print("pair audits",len(quality),"pass",len(ct),flush=True)
        if len(ct)>=72 or len(quality)>=96:
            break
    (OUT/"cube_registration.json").write_text(json.dumps(quality,indent=2))
    if ct:
        save_npz(DATA/"pairs.npz",ct=ct,target=target,detail=detail,fine=native,centers=coords)
    print("accepted",len(ct),"of",len(quality),"audited repeat-scan patches",flush=True)


def deposits():
    ct=Grid(ROOT/"data/s2_ct")
    ink=Grid(ROOT/"data/s2_ink3d")
    keys=sorted(tuple(map(int,f.relative_to(ct.folder).parts)) for f in ct.folder.glob("*/*/*") if f.name.isdigit())
    rng=rng_for("Paris4 deposits")
    images, labels, coords=[],[],[]
    for i in rng.permutation(len(keys)):
        key=np.array(keys[i])
        lo=key*32+8
        label=ink.box(lo,lo+SIDE)
        if label is None or np.mean(label>20)<.0005:
            continue
        patch=ct.box(lo*4,(lo+SIDE)*4)
        if patch is None:
            continue
        image=patch.reshape(SIDE,4,SIDE,4,SIDE,4).mean((1,3,5))
        if (image>0).mean()<.98:
            continue
        # Keep non-overlapping cuboids, including a 16-voxel gap.
        if any(np.max(np.abs(lo-j))<SIDE+16 for j in coords):
            continue
        images.append(np.rint(image).astype(np.uint8))
        labels.append(label)
        coords.append(lo)
        if len(images)>=240:
            break
    save_npz(DATA/"deposits.npz",ct=images,target=labels,origins=coords)
    print("registered weak deposit cubes",len(images),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["corpus","pairs","deposits"])
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    cat=json.loads(CAT.read_text())["samples"]
    if args.task=="corpus":
        run_corpus(cat)
    elif args.task=="pairs":
        paired(cat)
    else:
        deposits()
