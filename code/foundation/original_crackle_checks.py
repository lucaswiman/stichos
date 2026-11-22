"""Match ink and background sites for brightness, contrast and generic groove response."""
import json
import cv2
import numpy as np
from scipy.spatial import cKDTree
from original_crackle_data import OUT
from original_crackle_model import normalize
from original_crackle_evaluate import baseline
from train_cubes import write_json


def main():
    result={}
    for name in ("pi_native","sigma_native","yk"):
        src=np.load(OUT/f"{name}_map.npz")
        im=normalize(src["image"]);truth=src["reference"];keep=src["eligible"]
        p=src["score"];smooth=cv2.GaussianBlur(im,(0,0),6)
        var=np.maximum(0,cv2.GaussianBlur(im**2,(0,0),6)-smooth**2)
        quality=np.stack([smooth,np.sqrt(var),baseline(im)],axis=-1)
        axes=np.mgrid[12:len(im)-12:12,12:im.shape[1]-12:12].reshape(2,-1).T
        y,x=axes.T;sites=axes[keep[y,x]];y,x=sites.T
        f=quality[y,x];f=(f-np.median(f,axis=0))/np.maximum(np.std(f,axis=0),1e-6)
        val=truth[y,x];fg=sites[val];bg=sites[~val]
        tree=cKDTree(bg)
        matched=[]
        for i,xy in enumerate(fg):
            candidates=np.array(tree.query_ball_point(xy,180),dtype=int)
            if not len(candidates):continue
            # Require each of the three control statistics to agree within half a
            # standard deviation. Accept only the best joint match per ink site.
            diff=np.abs(f[val][i]-f[~val][candidates])
            good=(diff<=.5).all(-1)
            if not good.any():continue
            ids=candidates[good];j=ids[np.argmin((diff[good]**2).sum(-1))]
            matched.append((xy.tolist(),bg[j].tolist()))
        pts=np.array(matched)
        a,b=pts[:,0].T,pts[:,1].T
        diff=p[tuple(a)]-p[tuple(b)]
        wins=(diff>0)+.5*(diff==0)
        blocks=np.unique(pts[:,0]//80,axis=0,return_inverse=True)[1]
        # Negative sites can recur across blocks. These intervals are descriptive.
        means=np.bincount(blocks,weights=wins)/np.bincount(blocks)
        boots=np.random.default_rng(872).choice(means,(2000,len(means))).mean(1)
        result[name]=dict(pairs=len(pts),distinct_background=len(np.unique(pts[:,1],axis=0)),wins=float(wins.mean()),
            equal_block_wins=float(means.mean()),block_interval=np.quantile(boots,[.025,.975]).tolist(),n_blocks=len(means))
    write_json(OUT/"matched_texture.json",result)
    print(result)

if __name__=="__main__":main()
