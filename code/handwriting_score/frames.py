import json, numpy as np
from hs_core import *
def cut_frames(aw, vw, s, area=4.0, min_valid=0.8):
    side = side_px(area); st = side // 2; fr = []
    for y in range(0, aw.shape[0] - side + 1, st):
        for x in range(0, aw.shape[1] - side + 1, st):
            vf = vw[y:y+side, x:x+side].mean()
            if vf >= min_valid: fr.append(dict(id=len(fr), y=y, x=x, side=side, valid=float(vf)))
    # weak label: annotated letter-box centres (official, ds8 coords) inside frame
    boxes = json.load(open(f"{P}/code/greek_htr/real_letters.json"))["official"]
    cs = np.array([[(b[1]+b[3])/2*s, (b[2]+b[4])/2*s] for b in boxes])  # (x,y) working coords
    for f in fr:
        f["weak"] = int(((cs[:,0]>=f["x"])&(cs[:,0]<f["x"]+side)&(cs[:,1]>=f["y"])&(cs[:,1]<f["y"]+side)).sum())
    return fr
