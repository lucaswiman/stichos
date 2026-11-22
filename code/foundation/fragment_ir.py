"""Locked transfer from surface donor models to independent fragment infrared labels."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import requests
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from train_surface import ARMS,OUT,Encoder,base_input,norm_observed
from report_surface import bootstrap_ap

URL="https://dl.ash2txt.org/fragments/Frag1/PHercParis2Fr47.volpkg/working/54keV_exposed_surface/"
CACHE=OUT/"fragment_cache"
BANDS=[768,2304,3840,5376,6912]
LAYERS=list(range(8,54,3))
W,H=6330,8181
N=W//384


def read_range(url,start,stop):
    for attempt in range(3):
        try:
            r=requests.get(url,headers={"Range":f"bytes={start}-{stop-1}"},timeout=(10,60))
            if r.status_code!=206 or not r.headers.get("Content-Range","").startswith(f"bytes {start}-{stop-1}/"):
                raise ValueError(f"Unexpected byte range {r.status_code} {r.headers.get('Content-Range')}")
            if len(r.content)!=stop-start:
                raise ValueError("Truncated TIFF range")
            return r.content
        except (requests.RequestException,ValueError):
            if attempt==2:
                raise


def layer(z):
    out=CACHE/f"layer{z:02d}.npy"
    if out.exists():
        return np.load(out)
    url=URL+f"surface_volume/{z:02d}.tif"
    header=read_range(url,0,262)
    assert header[:4]==b"MM\x00*"
    n=struct.unpack_from(">H",header,8)[0]
    tags={k:(t,n,v) for k,t,n,v in (struct.unpack_from(">HHII",header,10+12*i) for i in range(n))}
    assert tags[256][-1]==W and tags[257][-1]==H and tags[258][-1]>>16==16
    assert tags[259][-1]>>16==1 and tags[273][1]==1 and tags[279][-1]==W*H*2
    offset=tags[273][-1]
    parts=[]
    for y in BANDS:
        buf=read_range(url,offset+y*W*2,offset+(y+384)*W*2)
        img=np.frombuffer(buf,dtype=">u2").reshape(384,W)[:,:384*N]
        reduced=img.reshape(128,3,128*N,3).mean((1,3))
        parts.append((reduced/256).round().clip(0,255).astype(np.uint8))
    result=np.stack(parts)
    tmp=out.with_suffix(".part.npy");np.save(tmp,result);tmp.replace(out)
    return result


def ref(name):
    file=CACHE/(name+".png")
    if not file.exists():
        r=requests.get(URL+file.name,timeout=120)
        r.raise_for_status()
        with Image.open(io.BytesIO(r.content)) as im:
            assert im.size==(W,H)
        temp=file.with_suffix(".part");temp.write_bytes(r.content);temp.replace(file)
    im=np.asarray(Image.open(file).convert("L"))
    return np.stack([im[y:y+384,:384*N].reshape(128,3,128*N,3).mean((1,3)) for y in BANDS])


def patchify(a):
    return np.stack([band[:,x:x+128] for band in a for x in range(0,128*N,128)])


def evaluate(score,label,valid,ids,next_ids):
    center=np.s_[:,32:96,32:96]
    scores=score[ids][center]
    shifted=score[next_ids][center]
    y=label[ids][center]
    mask=(valid[ids][center]&valid[next_ids][center])
    truth=y[mask]
    return dict(ap=float(average_precision_score(truth,scores[mask])),
                auc=float(roc_auc_score(truth,scores[mask])),
                shifted_ap=float(average_precision_score(truth,shifted[mask]))),scores,mask,y


def boot(scores,y,mask,blocks,weights):
    edges=np.unique(np.quantile(scores[mask],np.linspace(0,1,513)[1:-1]))
    hist=np.zeros((weights.shape[1],len(edges)+1,2),int)
    for i,b in enumerate(blocks):
        a=np.searchsorted(edges,scores[i][mask[i]])
        target=y[i][mask[i]].astype(int)
        hist[b]+=np.bincount(2*a+target,minlength=2*(len(edges)+1)).reshape(-1,2)
    return bootstrap_ap(hist,weights)


def main():
    CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with ThreadPoolExecutor(6) as ex:
        ct=patchify(np.stack(list(ex.map(layer,LAYERS)),axis=-1))
    x=torch.from_numpy(ct).cuda().permute(0,3,1,2)
    mask=patchify(ref("mask"))==255
    y=patchify(ref("inklabels"))>127.5
    ir=-patchify(ref("ir"))
    ids=[i for i in range(len(ct)) if i%N<N-1 and np.any(mask[i,32:96,32:96]&mask[i+1,32:96,32:96])]
    next_ids=np.add(ids,1)
    ir_stat,_,valid,truth=evaluate(ir,y,mask,ids,next_ids)
    grid=[(i//N,(i%N)//3) for i in ids]
    groups=sorted(set(grid));blocks=[groups.index(b) for b in grid]
    weights=np.random.default_rng(20261120).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=500)
    result=dict(planes=LAYERS,native_bands=BANDS,shifted_pixels_native=384,
                ids=ids,prevalence=float(truth[valid].mean()),n=int(valid.sum()),
                blocks=len(groups),ir=ir_stat,models={})
    boots={}
    for arm in ARMS:
        item={}
        bootstrap=[]
        shift_bootstrap=[]
        for seed in range(3):
            tag=f"{arm}_{seed}_full_tune"
            ck=torch.load(OUT/"surface_5000_400"/(tag+".pt"),weights_only=True)
            enc,head=Encoder().cuda().eval(),nn.Conv2d(24,1,1).cuda().eval()
            enc.load_state_dict(ck["encoder"]);head.load_state_dict(ck["head"])
            with torch.inference_mode():
                for key,xx in (("primary",x),("reversed",x.flip(1))):
                    pred=[]
                    for xx1 in xx.split(32):
                        f=enc(norm_observed(base_input(xx1)))
                        pred.append(F.interpolate(head(f),size=(128,128),mode="bilinear",
                                                  align_corners=False)[:,0].cpu().numpy())
                    full_scores=np.concatenate(pred)
                    metric,scores,valid,truth=evaluate(full_scores,y,mask,ids,next_ids)
                    item.setdefault(key,[]).append(metric)
                    if key=="primary":
                        bootstrap.append(boot(scores,truth,valid,blocks,weights))
                        shifted=full_scores[next_ids,32:96,32:96]
                        shift_bootstrap.append(boot(shifted,truth,valid,blocks,weights))
        boots[arm]=np.mean(bootstrap,axis=0)
        item["delta_ap_interval"]=np.nanquantile(boots[arm]-boots["scratch"],[.025,.975]).tolist()
        item["alignment_interval"]=np.nanquantile(boots[arm]-np.mean(shift_bootstrap,axis=0),[.025,.975]).tolist()
        result["models"][arm]=item
    (OUT/"fragment_ir.json").write_text(json.dumps(result,indent=2))
    lines=["# Exposed-fragment optical benchmark","","No weights or settings were fitted on this specimen. "
           f"PHerc. Paris 2 Fr 47 contributed {len(ids)} aligned patch pairs in {len(groups)} spatial blocks "
           f"and {result['n']:,} covered model-grid pixels. The infrared-derived ink prevalence was {result['prevalence']:.3f}. "
           f"Infrared darkness reached AP {ir_stat['ap']:.3f} aligned and {ir_stat['shifted_ap']:.3f} after shifting 1.24 mm. "
           "This optical check measures alignment with labels drawn from the same photograph.","",
           "| Frozen donor checkpoint | Aligned AP | AUROC | Shifted AP | Reversed AP | ΔAP vs shifted [95% interval] | ΔAP vs scratch [95% interval] |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    exact=lambda a,k,metric:np.mean([v[metric] for v in result["models"][a][k]])
    for arm in ARMS:
        m=result["models"][arm];lo,hi=m["delta_ap_interval"]
        slo,shi=m["alignment_interval"]
        ap=exact(arm,"primary","ap")
        lines.append(f"| {arm} | {ap:.3f} | {exact(arm,'primary','auc'):.3f} | "
                     f"{exact(arm,'primary','shifted_ap'):.3f} | {exact(arm,'reversed','ap'):.3f} | "
                     f"{ap-exact(arm,'primary','shifted_ap'):+.3f} [{slo:+.3f}, {shi:+.3f}] | "
                     f"{ap-exact('scratch','primary','ap'):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    lines+=["","The primary column averages the three fixed, fully donor-fine-tuned seeds. A positive AP difference versus scratch can occur "
            "even when the shifted CT prediction performs as well as the aligned prediction. Compare both columns. "
            "The block intervals use 500 paired resamples on one exposed fragment. Source labels came exclusively from PHerc0814 and PHerc0009B. "
            "The six self-supervised training objects and both rolled-scroll evaluation objects excluded PHerc. Paris 2 Fr 47. "
            "These compact checkpoints were trained from random weights within the project.","",
            "Data used in this benchmark were obtained from EduceLab-Scrolls. The exposed 54 keV acquisition and its infrared ink tracing "
            "have independent sensing modalities. The study authors registered infrared photography to the flattened CT surface. "
            "The fixed plane order was the public file order around plane 32. The anatomical sign relative to the two donor meshes "
            "has not been independently established. Resampling reduced the nominal 3.24 µm pitch to 9.72 µm and discarded finer information. "
            "The sampled surface is exposed to air. In a rolled scroll, both sides can be adjacent to papyrus. "
            "[EduceLab-Scrolls methods](https://arxiv.org/html/2304.02084) · "
            "[Official fragment release](https://dl.ash2txt.org/fragments/Frag1/PHercParis2Fr47.volpkg/working/54keV_exposed_surface/) · "
            "[Locked protocol](fragment_protocol.md) · [Per-seed measurements](fragment_ir.json)",""]
    (OUT/"fragment_ir.md").write_text("\n".join(lines))

if __name__=="__main__":
    main()
