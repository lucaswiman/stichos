"""Build a score-blind matched-groove cohort on six additional Paris 4 segments."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import local
from time import sleep

import cv2
import numpy as np
import requests
import zarr

from train_cubes import ROOT, atomic, write_json

RUN = ROOT / "outputs/foundation/extended_texture"
DATA = ROOT / "data/extended_texture"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments"
SEGMENTS = ("20230929220926","20231007101619","20231012184424",
            "20231031143852","20231106155351","20231210121321")
CT = "surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr/2"
LABELS = "ink-labels/2.4um-volume-20260411134726/20260918"
SIDE = 512
RADIUS = 51
LOCAL = local()


def fetch(url, byte_range=None, missing_ok=False):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
    for attempt in range(4):
        try:
            r = LOCAL.session.get(url, headers=headers, timeout=45)
            if r.status_code == 404 and missing_ok:
                return None
            r.raise_for_status()
            if byte_range:
                start, end = byte_range
                if r.status_code == 200:
                    if len(r.content) < end+1:
                        raise ValueError("Short full chunk")
                    return r.content[start:end+1]
                if not r.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/") or len(r.content)!=end-start+1:
                    raise ValueError("Unexpected CT byte range")
            return r.content
        except (ValueError, requests.RequestException):
            if attempt == 3:
                raise
            sleep(1+attempt)


def labels(segment, kind):
    path = DATA / segment / kind
    url = f"{BASE}/{segment}/{LABELS}/{kind}.zarr/2"
    for key in ["zarr.json","c/0/0"]:
        dest = path/key
        if not dest.exists():
            blob = fetch(url+"/"+key)
            atomic(dest, lambda f: f.write(blob))
    a = zarr.open_array(str(path),mode="r")
    shard = json.loads((path/"zarr.json").read_text())["chunk_grid"]["configuration"]["chunk_shape"]
    if any(n>s for n,s in zip(a.shape,shard)):
        raise ValueError(f"Expected one label shard in {path}")
    return a[:]


def ct_tile(segment, origin, pool):
    block = 128
    size = block**2
    def chunk(idx):
        y,x = idx
        cy,cx = np.array(origin)//block + [y,x]
        data = fetch(f"{BASE}/{segment}/{CT}/0/{cy}/{cx}", (50*size,54*size-1), missing_ok=True)
        if data is None:
            return np.zeros((block,block),dtype=np.uint8)
        sub = np.frombuffer(data,np.uint8).reshape(4,block,block)
        return np.round(np.minimum(sub,200).mean(0)).astype("uint8")
    indices = list(np.ndindex(4,4))
    tiles = list(pool.map(chunk,indices))
    return np.block([tiles[i:i+4] for i in range(0,16,4)])


def distances(mask):
    framed = np.pad(mask.astype("uint8"),1)
    return cv2.distanceTransform(framed, cv2.DIST_C, 3)[1:-1,1:-1]


def candidates(pos, neg):
    core, bare = distances(pos), distances(neg)
    inside_fraction = cv2.boxFilter((core >= 2).astype("float32"), -1, (103,103))
    grid = np.mgrid[72:SIDE-72:9,72:SIDE-72:9].reshape(2,-1).T
    y,x = grid.T
    fg = grid[(core[y,x]>=4)&(inside_fraction[y,x]>=.25)]
    bg = grid[bare[y,x] >= RADIUS+2]
    return fg, bg


def pairs(ct, pos, neg, rng):
    measured = ct>0
    fg, bg = candidates(pos & measured, neg & measured)
    clear = distances(measured)
    fg = fg[clear[tuple(fg.T)] >= 54]
    if not len(fg) or not len(bg):
        return []
    s = cv2.GaussianBlur(ct.astype("float32"),(0,0),1.2)
    ridge = cv2.boxFilter(np.maximum(cv2.GaussianBlur(s,(0,0),3)-s,0),-1,(103,103))
    strength = ridge[tuple(bg.T)]
    seen = np.zeros(len(bg),bool)
    rows = []
    for i in rng.permutation(len(fg)):
        distance = np.linalg.norm(bg-fg[i],axis=1)
        idx = np.flatnonzero((distance<=250)&~seen)
        if not len(idx):
            continue
        near = idx[np.argsort(distance[idx],kind="stable")[:32]]
        hard = near[np.argmax(strength[near])]
        seen[hard] = True
        rows.append([fg[i].tolist(),bg[near[0]].tolist(),bg[hard].tolist()])
        if len(rows)==16:
            break
    return rows


def prepare(segment, pool, excluded_origins=(), adjacent_only=False):
    metadata = json.loads(fetch(f"{BASE}/{segment}/{CT}/.zarray"))
    if metadata["chunks"] != [109,128,128] or metadata["dtype"]!="|u1" or metadata["compressor"] is not None:
        raise ValueError(f"Unexpected CT layout on {segment}")
    ink = labels(segment,"inklabels")
    certainty = labels(segment,"supervision")
    assert list(ink.shape)==metadata["shape"][1:] and ink.shape==certainty.shape
    top = 1 if ink.max()==1 else 255
    known = 1 if certainty.max()==1 else 255
    h,w = ink.shape
    order = [(y,x) for y in range(0,h-SIDE+1,SIDE) for x in range(0,w-SIDE+1,SIDE)]
    rng = np.random.default_rng(int(segment))
    rows = []
    for j in rng.permutation(len(order)):
        y,x = order[j]
        if excluded_origins:
            distance = min(max(abs(y-yy), abs(x-xx)) for yy, xx in excluded_origins)
            keep = distance == SIDE if adjacent_only else distance > SIDE
            if not keep:
                continue
        i = ink[y:y+SIDE,x:x+SIDE]
        c = certainty[y:y+SIDE,x:x+SIDE]==known
        pos,neg = c&(i==top),c&(i==0)
        if pos.sum()<.25*103**2 or neg.sum()<103**2:
            continue
        fg,bg = candidates(pos,neg)
        if not len(fg) or not len(bg):
            continue
        ct = ct_tile(segment,(y,x),pool)
        local_rng = np.random.default_rng([int(segment),y,x])
        matched = pairs(ct,pos,neg,local_rng)
        if not matched:
            continue
        tile = f"{segment}_{y}_{x}"
        path = DATA / "tiles" / (tile+".npz")
        atomic(path,lambda f: np.savez_compressed(f,ct=ct,pos=pos,neg=neg))
        rows.append(dict(segment=segment,tile=tile,origin_yx=[y,x],pairs=matched,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if len(rows)==20:
            break
    print(segment,len(rows),sum(len(r["pairs"]) for r in rows),flush=True)
    return rows


def main():
    cv2.setNumThreads(1)
    rows = []
    with ThreadPoolExecutor(16) as pool:
        for segment in SEGMENTS:
            rows.extend(prepare(segment,pool))
    write_json(RUN/"sites.json",dict(specimen="PHercParis4",segments=SEGMENTS,tiles=rows))


if __name__=="__main__":
    main()

