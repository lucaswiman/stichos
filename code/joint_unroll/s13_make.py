"""S1.3: build mixed windows (recipient layers [0,t) + donor layers [t,62) of the 23..84 window) and run inference. python -I s13_make.py"""
import numpy as np, subprocess, os, sys
R="/home/lucaswiman/personal/scrollprize"; V=f"{R}/data/crop_20230702185753_big/vol_y3584_x14336_12288.npy"; M=f"{R}/outputs/joint_unroll/S1/maps"
v=np.load(V,mmap_mode="r"); rec=np.ascontiguousarray(v[23:85,7680:9728,1536:3584]); don=np.ascontiguousarray(v[23:85,9472:11520,3072:5120])
for t in (12,22,27,31,35,40,50):
    out=f"{M}/R3_t{t}.npy"
    if os.path.exists(out): continue
    mix=np.concatenate([rec[:t],don[t:]]); np.save(f"/tmp/s13_mix.npy",mix)
    subprocess.run([f"{R}/.venv/bin/python","-I",f"{R}/code/joint_unroll/infer_window.py","/tmp/s13_mix.npy",f"{R}/data/model_ink_canonical_2um/r152_3ddec_v2_l5_epoch13.ckpt",out,"--z0","0","--z1","62"],stdout=open(f"{M}/R3_t{t}.log","w"),stderr=subprocess.STDOUT)
