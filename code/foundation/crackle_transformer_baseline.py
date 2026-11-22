"""Compare the previous texture reader with and without known ink interiors."""
from concurrent.futures import ProcessPoolExecutor
import json

import cv2
import numpy as np

from crackle_probe import REGIONS, crop, describe, load_data
from crackle_scores import fit, paris_regions, read
from crackle_transformer_evaluate import summary
from crackle_transformer_ssl import RUN
from train_cubes import write_json


def full_features(ct):
    """Five depth planes on a 103 square working grid per site, no labels."""
    if ct.shape[1:]!=(5,103,103):
        raise ValueError("Expected N × 5 × 103 × 103 CT values")
    support=np.ones((103,103),bool)
    # Process each crop in the same array layout used for standalone inference.
    return np.stack([describe(np.ascontiguousarray(site[None]),support,None,
                              all_sites=True)["texture"][0] for site in ct])


def features(name):
    cv2.setNumThreads(1)
    ct,_,_,_=load_data(name)
    rows=read(name)
    for r in rows:
        if r["size"]!=103:
            continue
        crops=np.stack([crop(ct,loc,51) for loc in r["yx"]])
        r["full"]=full_features(crops).tolist()
    return [r for r in rows if r["size"]==103 and not r["named"]]


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        loaded=dict(zip(["1","3",*REGIONS],pool.map(features,["1","3",*REGIONS])))
    train=loaded["1"]
    old=fit(train,"texture")
    new=fit([dict(r,features={"texture":r["full"]}) for r in train],"texture")
    write_json(RUN/"texture_ranker.json",dict(interior_trained=old.tolist(),full_trained=new.tolist(),
               full_field=103,depth_planes_fragment=[24,28,32,36,40],depth_channels_paris=[4,6,7,8,10]))
    def key(r):
        return r["name"],tuple(tuple(v) for v in r["yx"])
    allowed={key(r) for r in paris_regions() if r["size"]==103 and r["name"]!="pilot_r7"}
    paris=[r for n in REGIONS for r in loaded[n] if key(r) in allowed]
    assert len(paris)==len(allowed)
    result={}
    for ep,rows in (("Paris4",paris),("Fragment3",loaded["3"])):
        groups=[r["name"] if ep=="Paris4" else str(r["block"]) for r in rows]
        result[ep]={}
        for j,ctrl in ((1,"ordinary"),(2,"grooved")):
            out={};wins={}
            for tag,coef,oracle in (("marked_train_marked_test",old,True),
                                    ("marked_train_full_test",old,False),("full_train_full_test",new,False)):
                p=np.array([r["features"]["texture"] if oracle else r["full"] for r in rows])@coef
                d=p[:,0]-p[:,j]
                wins[tag]=(d>0)+.5*(d==0)
                out[tag]=summary(wins[tag],groups)
            out["deployable_minus_marked"]=summary(wins["full_train_full_test"]-wins["marked_train_marked_test"],groups)
            result[ep][ctrl]=out
    write_json(RUN/"texture_baseline.json",result)


if __name__=="__main__":
    main()
