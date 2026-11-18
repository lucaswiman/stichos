"""T2 blind pair tiles: official (2.4um scan) vs 1.129um-scan map, same 1 cm window, 48 frames. Same format as e3_pairs.py (1286x640, random side, shared random mirror, key in pairs_key/).
Each side is rendered from the 9.6um-grid frame (1042 px -> 640 area), after a per-side linear stretch (1st..99.5th percentile of that side's window -> 0..255) so a global brightness
difference between the two scans' maps does not identify the model."""
import sys, os, json, pickle, numpy as np, cv2
R="/home/lucaswiman/personal/scrollprize"; O1=f"{R}/outputs/scoring_eval/T1"; O2=f"{R}/outputs/scoring_eval/T2"
S0=1.0620; S=1042
o=np.load(f"{O1}/off_ds4.npy"); q=cv2.resize(np.load(f"{O1}/p1_ds4.npy").astype(np.float32),None,fx=1/S0,fy=1/S0,interpolation=cv2.INTER_AREA)
D=pickle.load(open(f"{O2}/frames.pkl","rb"))["n"]; meta=D["meta"]
ok=[i for i in range(len(meta)) if meta[i,4]>0.5 and (D["p1"][i]==0).mean()<0.01 and (D["off"][i]==0).mean()<0.01 and (D["off"][i]>127).mean()>0.06]
rng=np.random.default_rng(42); order=rng.permutation(ok); chosen=[]
for sep in (1042,900,780,650,521,400):
    for i in order:
        if i in chosen: continue
        if all(max(abs(meta[i,0]-meta[j,0]),abs(meta[i,1]-meta[j,1]))>=sep for j in chosen): chosen.append(i)
        if len(chosen)==48: break
    if len(chosen)==48: break
print("usable",len(ok),"chosen",len(chosen))
os.makedirs(f"{O2}/pairs/tiles",exist_ok=True); os.makedirs(f"{O2}/pairs_key",exist_ok=True)
def render(a):
    lo,hi=np.percentile(a,[1,99.5]); a=np.clip((a.astype(np.float32)-lo)/max(hi-lo,1)*255,0,255).astype(np.uint8)
    return cv2.resize(a,(640,640),interpolation=cv2.INTER_AREA)
key=[]
for n,i in enumerate(rng.permutation(chosen)):
    y,x,dy,dx,ncc=meta[i]; y,x,dy,dx=int(y),int(x),int(dy),int(dx)
    a=render(o[y:y+S,x:x+S]); b=render(q[y+dy:y+dy+S,x+dx:x+dx+S].astype(np.uint8))
    off_left=bool(rng.random()<0.5); mir=bool(rng.random()<0.5); L,Rr=(a,b) if off_left else (b,a)
    if mir: L,Rr=L[:,::-1],Rr[:,::-1]
    cv2.imwrite(f"{O2}/pairs/tiles/{n:03d}.png",np.hstack([L,np.full((640,6),128,np.uint8),Rr]))
    key.append(dict(tile=f"{n:03d}",frame_index=int(i),y96=y,x96=x,shift=[dy,dx],ncc=float(ncc),official_side="left" if off_left else "right",mirrored=mir))
json.dump(key,open(f"{O2}/pairs_key/key.json","w"),indent=1); print(len(key),"tiles")
