"""T1 prep: downsampled (x8) copies of official 2.4um map, 1.129um-scan map, labels, supervision for registration."""
import sys, os, glob, numpy as np, cv2, tifffile, zarr
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T1"
def ds(a,f): 
    h,w=a.shape; return cv2.resize(a[:h//f*f,:w//f*f],(w//f,h//f),interpolation=cv2.INTER_AREA)
off=tifffile.imread(glob.glob(f"{R}/data/official_pred_20230702185753/*.tif")[0]); np.save(f"{O}/off_ds8.npy",ds(off,8)); del off
p1=tifffile.imread(f"{R}/data/T1_pred1um/pred1um.tif"); np.save(f"{O}/p1_ds8.npy",ds(p1,8)); del p1
for nm in("inklabels","supervision"):
    z=zarr.open_group(f"{R}/data/T1_labels/{nm}.zarr",mode='r'); np.save(f"{O}/{nm}_ds8.npy",ds(z['0'][:],8) if False else z['3'][:] if False else ds(z['0'][:],8))
print("ok")
