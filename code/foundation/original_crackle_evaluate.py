"""Raw-scan localization, visual controls and independent optical transfer."""
import json
import cv2
import numpy as np
import tifffile
from sklearn.metrics import average_precision_score,roc_auc_score
from original_crackle_data import CACHE,DATA,OUT,readcase,u8
from original_crackle_model import load,scan,normalize,group
from original_crackle_raw import original,warp
from crackle_data import OUT as EARLIER
from train_cubes import write_json


def baseline(im):
    x=normalize(im);g=cv2.GaussianBlur(x,(0,0),1.6)
    dxx=cv2.Sobel(g,-1,2,0);dyy=cv2.Sobel(g,-1,0,2);dxy=cv2.Sobel(g,-1,1,1)
    root=np.sqrt((dxx-dyy)**2+4*dxy**2)
    large=(dxx+dyy+root)/2;small=(dxx+dyy-root)/2
    return cv2.GaussianBlur(np.maximum(large-np.abs(small),0),(0,0),8)


def shuffled(im):
    # Preserve the CT histogram and coarse illumination of each 16 by 16 tile.
    out=im.copy();rng=np.random.default_rng(912273)
    for y in range(0,len(im),16):
        for x in range(0,im.shape[1],16):
            patch=im[y:y+16,x:x+16]
            out[y:y+16,x:x+16]=rng.permutation(patch.ravel()).reshape(patch.shape)
    return out


def metrics(p,truth,keep):
    y=truth[keep];s=p[keep]
    return dict(auc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),prevalence=float(y.mean()),
                n=len(y),ink=int(y.sum()),mean_ink=float(s[y].mean()),mean_background=float(s[~y].mean()))


def oracle_area(mask,radius,margin):
    yes=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    no=cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5)
    keep=(yes>=radius)|((no>=radius)&(no<=margin))
    keep[:16]=False;keep[-16:]=False;keep[:,:16]=False;keep[:,-16:]=False
    return keep


def bootstrap(p,truth,keep,block):
    # Whole-block bootstrap includes pure foreground and pure background blocks.
    yy,xx=np.nonzero(keep)
    yy,xx=yy[::4],xx[::4]
    groups,ix=np.unique((yy//block)*10000+xx//block,return_inverse=True)
    s=p[yy,xx];y=truth[yy,xx].astype(int)
    q=np.unique(np.quantile(s,np.linspace(0,1,257)[1:-1]))
    bins=np.searchsorted(q,s);nb=len(q)+1
    hist=np.bincount(ix*2*nb+bins*2+y,minlength=len(groups)*nb*2).reshape(len(groups),nb,2)
    rng=np.random.default_rng(910)
    w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=1000)
    b,v=(w@hist[:,:,k] for k in (0,1))
    den=b.sum(1)*v.sum(1);good=den>0
    a=(v*(b.cumsum(1)-b*.5)).sum(1)[good]/den[good]
    return dict(auc95=np.quantile(a,[.025,.975]).tolist(),groups=len(groups))


def evaluate_picture(name,im,ref,models,threshold,arrays=None):
    mask=ref>0
    def predict(a):return np.mean([scan(m,a) for m in models],axis=0)
    if arrays is None:
        arrays=dict(detector=predict(im),shuffle=predict(shuffled(im)),grooves=baseline(im),
                    brightness=cv2.GaussianBlur(normalize(im),(0,0),8))
    pred=arrays["detector"]
    keep=oracle_area(mask,12,120)
    rec={k:metrics(a,mask,keep) for k,a in arrays.items()}
    rec.update(bootstrap(pred,mask,keep,80))
    rec["interior24"]=metrics(pred,mask,oracle_area(mask,24,120))
    # Spatial null on a common central support, no wrap-around.
    shiftkeep=keep.copy()
    offset=min(64,min(mask.shape)//6)
    shiftkeep[:offset]=False;shiftkeep[-offset:]=False;shiftkeep[:,:offset]=False;shiftkeep[:,-offset:]=False
    rec["aligned_common"]=metrics(pred,mask,shiftkeep)["auc"]
    rec["shifted"]=[metrics(np.roll(pred,(dy*offset,dx*offset),(0,1)),mask,shiftkeep)["auc"]
                    for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,1),(1,-1),(-1,-1),(1,1))]
    cutoff=np.quantile(pred[keep],.90)
    rec["precision_top_10pct"]=float(mask[keep&(pred>=cutoff)].mean())
    picked=(pred>=threshold)&keep
    rec["fixed_threshold"]=dict(threshold=threshold,precision=float(mask[picked].mean()) if picked.any() else None,
                                sensitivity=float(picked[mask&keep].mean()),area_fraction=float(picked[keep].mean()))
    np.savez_compressed(OUT/f"{name}_map.npz",image=im,score=pred,reference=mask,eligible=keep)
    return rec


def optical(models):
    plane=tifffile.imread(CACHE/"3/28.tif")
    mask=cv2.imread(str(CACHE/"3/inklabels.png"),0)
    valid=cv2.imread(str(CACHE/"3/mask.png"),0)
    corners=np.asarray(json.loads((EARLIER/"registration.json").read_text())["yk"]["corners_native_xy"])
    xy0=corners.min(0).astype(int);xy1=corners.max(0).astype(int)+1
    scale=3.24/8
    def resized(a,interp):
        return cv2.resize(a,None,fx=scale,fy=scale,interpolation=interp)
    im=resized(plane,cv2.INTER_AREA)
    lab=resized(mask,cv2.INTER_AREA)>127
    full=resized(valid,cv2.INTER_AREA)==255
    pred=np.mean([scan(m,im) for m in models],axis=0)
    x0,y0=np.rint(xy0*scale).astype(int);x1,y1=np.rint(xy1*scale).astype(int)
    site=np.zeros_like(lab);site[y0:y1,x0:x1]=True
    support=oracle_area(lab,3,90)&full
    r={}
    for name,where in (("yk",site),("outside",~cv2.dilate(site.astype(np.uint8),np.ones((151,151),np.uint8)).astype(bool))):
        k=where&support
        r[name]=metrics(pred,lab,k)|bootstrap(pred,lab,k,80)
    rows=json.loads((EARLIER/"3.json").read_text())
    for name,select in (("yk_pairs",lambda q:q["named"]),("fragment_pairs",lambda q:not q["named"])):
        picks=[q for q in rows if q["size"]==25 and select(q)]
        points=np.rint((np.array([q["yx"] for q in picks])*3+1)*scale).astype(int)
        scores=pred[points[:,:,0],points[:,:,1]]
        dx=scores[:,0,None]-scores[:,1:]
        win=(dx>0)+.5*(dx==0)
        blocks=np.array([str(q["block"]) for q in picks])
        parts=np.stack([win[blocks==b].mean(0) for b in sorted(set(blocks))])
        r[name]=dict(n=len(win),wins=win.sum(0).tolist(),regional=parts.mean(0).tolist())
    r["plane"]=28
    np.savez_compressed(OUT/"yk_map.npz",image=im[y0:y1,x0:x1],reference=lab[y0:y1,x0:x1],
                        score=pred[y0:y1,x0:x1],eligible=support[y0:y1,x0:x1])
    return r


def main():
    import torch
    cv2.setNumThreads(2);torch.set_num_threads(2)
    models=[load(s) for s in (0,1)]
    reg=json.loads((OUT/"native_registration.json").read_text())
    negatives=[]
    for name in json.loads((OUT/"training_0.json").read_text())["validation"]:
        im,lab=readcase(name)
        p=np.mean([scan(m,im) for m in models],axis=0)
        negatives.extend(p[16:-16:3,16:-16:3][lab[16:-16:3,16:-16:3]==0])
    threshold=float(np.percentile(negatives,95))
    write_json(OUT/"operating_point.json",dict(threshold=threshold,selection="95th percentile of validation background"))
    full=original()
    full_scores=dict(detector=np.mean([scan(m,full) for m in models],axis=0),
                    shuffle=np.mean([scan(m,shuffled(full)) for m in models],axis=0),
                    grooves=baseline(full),brightness=cv2.GaussianBlur(normalize(full),(0,0),8))
    tifffile.imwrite(OUT/"Monster1_7_scores.tif",full_scores["detector"],compression="deflate")
    result={}
    for name in ("pi","sigma"):
        im=cv2.imread(str(CACHE/"handmer"/f"{name}.png"),0)
        ref=cv2.imread(str(OUT/f"{name}_reference.png"),0)
        result[name+"_published"]=evaluate_picture(name+"_published",im,ref,models,threshold)
        if reg.get(name,{}).get("native_ncc",0)>.40:
            m=reg[name]["affine"]
            scores={k:warp(v,m,im.shape) for k,v in full_scores.items()}
            result[name+"_native"]=evaluate_picture(name+"_native",warp(full,m,im.shape),ref,models,threshold,scores)
    result["optical"]=optical(models)
    inventory=json.loads((OUT/"inventory.json").read_text())
    result["unseen_series"]={}
    for key in inventory:
        if group(key)!="s5":continue
        im,y=readcase(key);mask=y>0
        p=np.mean([scan(m,im) for m in models],axis=0)
        keep=np.ones_like(mask);keep[:12]=False;keep[-12:]=False;keep[:,:12]=False;keep[:,-12:]=False
        result["unseen_series"][key]=metrics(p,mask,keep)
    write_json(OUT/"metrics.json",result)
    for k,v in result.items():
        if "detector" in v:print(k,v["detector"],v["shuffle"],flush=True)
    print("optical",result["optical"],flush=True)

if __name__=="__main__":main()
