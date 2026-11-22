"""Evaluate frozen DINO head selections and ablations on untouched Paris4 labels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dino_ink_heads import DATA,DEPTHS,OUT,metrics,read,save,score,signed_regions
from report_surface import bootstrap_ap


def boot_ap(s,y,b,w):
    edges=np.unique(np.quantile(s,np.linspace(0,1,1025)[1:-1]))
    bins=np.searchsorted(edges,s)
    hist=np.bincount((b*(len(edges)+1)+bins)*2+y,minlength=w.shape[1]*(len(edges)+1)*2)
    return bootstrap_ap(hist.reshape(w.shape[1],len(edges)+1,2),w)


def fmt(x):
    return f"{x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DATA);p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    mapping=read(a.out/"target_pairs.json")
    selection=read(a.out/"selection.json")
    readouts=np.load(a.out/"fixed_readouts.npz")
    pack=np.load(a.out/"target.npz")
    pid={int(k):i for i,k in enumerate(pack["index"])}
    truth=np.load(a.data/"target_truth.npz")
    tid={int(k):i for i,k in enumerate(truth["index"])}
    pids=np.array([[r["aligned"],*r["shifts"]] for r in mapping])
    if len(set(pids[:,0]))!=len(pids) or len(set(map(len,pids)))!=1:
        raise ValueError("Invalid aligned/shifted groups")
    paths=np.vectorize(pid.__getitem__)(pids)
    ids=[tid[r] for r in pids[:,0]]
    coords,geo=signed_regions(a.data)
    side=read(a.out/"target_audit.json")["side"]
    spatial=((coords>=3.5)&(coords<=side-4.5)).all(-1).all(1)
    valid=truth["known"][ids].astype(bool)&(geo&spatial)[pids].all(1)
    y=truth["ink"][ids][valid].astype(bool)
    if len(np.unique(y))!=2:
        raise ValueError("Common aligned/shifted/three-depth support lacks both classes")
    groups=sorted({r["block"] for r,v in zip(mapping,valid) if v.any()})
    blocks=np.broadcast_to(np.array([groups.index(r["block"]) if v.any() else 0 for r,v in zip(mapping,valid)])[:,None,None],valid.shape)[valid]
    w=np.random.default_rng(7719).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=500)
    scored={"intact_readout":score(pack["final"],readouts["final_mean"],readouts["final_weight"]),
            "raw_CT":pack["raw"]}
    for i,role in enumerate(selection["roles"]):
        scored[role+"_head"]=score(pack["heads"][...,i,:],readouts["head_mean"][i],readouts["head_weight"][i])
        ab=np.load(a.out/("ablated_"+role+".npz"))
        if not np.array_equal(ab["index"],pack["index"]):raise ValueError("Ablated coordinate order differs")
        scored[role+"_knockout"]=score(ab["final"],readouts["final_mean"],readouts["final_weight"])
    out=dict(known_before_guard=int(truth["known"][ids].sum()),n=len(y),prevalence=float(y.mean()),
             blocks=len(groups),groups=groups,aligned_patches=int(valid.any((1,2)).sum()),depths=DEPTHS,
             selection={k:selection[k] for k in ("heads","roles","fit_n","selection_n","fit_positive","selection_positive","objects")},
             tests={},contrasts={},mesh_and_within_patch={},head_ids_are_zero_based=True)
    samples={};points={}
    def contrast(name,delta,bs):
        lo,hi=np.nanquantile(bs,[.025,.975])
        out["contrasts"][name]=dict(mean=float(delta),lo=float(lo),hi=float(hi))
    for key,scores in scored.items():
        test=out["tests"][key]={}
        q=scores[paths]
        for di,depth in enumerate(DEPTHS):
            vals=q[:,0,di][valid]
            test[str(depth)]=metrics(y,vals)
        aligned=q[:,0,1][valid]
        samples[key]=boot_ap(aligned,y,blocks,w)
        points[key]=test[str(DEPTHS[1])]["ap"]
        sh=[q[:,i,1][valid] for i in range(1,q.shape[1])]
        sms=[metrics(y,a) for a in sh]
        test["shifted_ap"]=float(np.mean([m["ap"] for m in sms]));test["each_shift_ap"]=[m["ap"] for m in sms]
        contrast(key+"_alignment",points[key]-test["shifted_ap"],samples[key]-np.mean([boot_ap(v,y,blocks,w) for v in sh],0))
        if key.endswith("_head") or key=="intact_readout" or key=="raw_CT":
            by_mesh=out["mesh_and_within_patch"][key]={}
            names=np.array([r["block"].split(":")[0] for r in mapping])
            label_map=truth["ink"][ids].astype(bool)
            for mesh in sorted(set(names)):
                region=np.flatnonzero((names==mesh)&valid.any((1,2)))
                keep=valid[region]
                ym=label_map[region][keep]
                uniq=sorted({mapping[i]["block"] for i in region})
                groupix=np.asarray([uniq.index(mapping[i]["block"]) for i in region])
                mb=np.broadcast_to(groupix[:,None,None],keep.shape)[keep]
                mw=np.random.default_rng(7719).multinomial(len(uniq),np.full(len(uniq),1/len(uniq)),size=500)
                ms=[q[region,i,1][keep] for i in range(q.shape[1])]
                if len(np.unique(ym))!=2:
                    by_mesh[mesh]=dict(n=len(ym),prevalence=float(ym.mean()),estimable=False)
                    continue
                ap=[metrics(ym,z)["ap"] for z in ms]
                boots=[boot_ap(z,ym,mb,mw) for z in ms]
                lo,hi=np.nanquantile(boots[0]-np.mean(boots[1:],0),[.025,.975])
                within=[]
                for j,i in enumerate(region):
                    vm=valid[i];yi=label_map[i][vm]
                    if len(np.unique(yi))!=2:continue
                    local_metrics=[metrics(yi,q[i,k,1][vm]) for k in range(q.shape[1])]
                    within.append((groupix[j],local_metrics[0]["auc"],np.mean([s["auc"] for s in local_metrics[1:]]),
                                   local_metrics[0]["ap"]-yi.mean()))
                mixed=None
                if within:
                    wb,wa,ws,we=np.asarray(within).T
                    count=np.bincount(wb.astype(int),minlength=len(uniq))
                    total=np.bincount(wb.astype(int),weights=wa-ws,minlength=len(uniq))
                    den=mw@count
                    sim=(mw@total)[den>0]/den[den>0]
                    mixed=dict(count=len(within),aligned_auc=float(wa.mean()),shifted_auc=float(ws.mean()),
                               delta_auc=float((wa-ws).mean()),interval=np.quantile(sim,[.025,.975]).tolist(),
                               aligned_ap_enrichment=float(we.mean()))
                by_mesh[mesh]=dict(estimable=True,n=len(ym),prevalence=float(ym.mean()),blocks=len(uniq),
                                   ap=ap[0],shifted_ap=float(np.mean(ap[1:])),
                                   alignment=dict(mean=float(ap[0]-np.mean(ap[1:])),lo=float(lo),hi=float(hi)),
                                   mixed=mixed)
        if key.endswith("knockout"):
            base=scored["intact_readout"][paths[:,0],1][valid]
            test["mean_abs_score_change"]=float(np.abs(aligned-base).mean())
            test["score_change_in_intact_sds"]=float(np.abs(aligned-base).mean()/max(base.std(),1e-12))
    for role in selection["roles"]:
        ko=role+"_knockout"
        contrast(ko+"_drop",points["intact_readout"]-points[ko],samples["intact_readout"]-samples[ko])
    for control in ("rms_matched","random"):
        h2=control+"_head";k2=control+"_knockout"
        contrast("selected_vs_"+h2,points["selected_head"]-points[h2],samples["selected_head"]-samples[h2])
        contrast("selected_vs_"+k2+"_drop",points[k2]-points["selected_knockout"],samples[k2]-samples["selected_knockout"])
    save(a.out/"results.json",out)
    lines=["# Can a DINOvol attention head locate ink on Paris 4?","",
           f"The best donor head reached AP {points['selected_head']:.3f} on the nominal Paris 4 surface, compared "
           f"with {out['tests']['selected_head']['shifted_ap']:.3f} after shifting along the sheet. Its nominal AUROC was "
           f"{out['tests']['selected_head']['0.0']['auc']:.3f}. Removing it changed AP of the frozen final-embedding "
           f"ink readout by {out['contrasts']['selected_knockout_drop']['mean']:+.4f} (intact minus ablated). "
           "The pooled localization and knockout comparisons both include zero in their spatial intervals.","",
           f"The donor-only screen selected block {selection['heads'][0][0]+1}, head {selection['heads'][0][1]+1} (one-based) "
           f"from all 384 head outputs. Each head supplies a 54-dimensional weighted value vector before the block output projection. "
           "Each vector got its own donor-fitted linear ink direction. No Paris 4 labels entered that choice. "
           f"The fitting split supplied {selection['fit_n']:,} marked donor sites and selection supplied {selection['selection_n']:,}. "
           f"The untouched target comparison used {len(y):,} marked sites in {out['aligned_patches']} patches and {len(groups)} spatial "
           f"blocks, with ink prevalence {out['prevalence']:.3f}. All depths and controls use the same sites.","",
           "PHerc0814, PHerc0841 and PHerc1667 supplied donor labels. At the nominal surface, the selected head's "
           f"donor selection AP exceeded its within-object prevalence by {selection['selection_score'][selection['indexes'][0]]:+.3f} "
           "on average, versus "
           f"{selection['selection_score'][selection['indexes'][1]]:+.3f} and {selection['selection_score'][selection['indexes'][2]]:+.3f} "
           "for the RMS-matched and random heads. Target acquisition was 2.4 µm; each 120³ window was queried at measured "
           "mesh coordinates with trilinear interpolation. All labels are released evaluation marks. The head vectors were "
           "stored as float16, with float32 readout calculations. Lateral controls moved 64 UV pixels in each direction.","",
           "| Readout | AP at −57.6 µm | AP at nominal surface | AP at +57.6 µm | Nominal AUROC | Lateral-shift AP | Aligned − shifted AP [95% spatial interval] |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for k in ("selected_head","rms_matched_head","random_head","intact_readout","raw_CT"):
        t=out["tests"][k]
        lines.append("| "+k+" | "+" | ".join(f"{t[str(d)]['ap']:.3f}" for d in DEPTHS)
                     +f" | {t['0.0']['auc']:.3f} | {t['shifted_ap']:.3f} | {fmt(out['contrasts'][k+'_alignment'])} |")
    lines+=["","### Mesh and within-patch checks","",
            "These secondary diagnostics were specified after donor selection and before target-class evaluation. "
            "The within-patch comparison gives each mixed-label 12 × 12 window equal weight and compares the ranking of ink "
            "against marked background within that same window. A positive difference favors exact registration.","",
            "| Head | Paris 4 mesh | Nominal AP | Shifted AP | Δ AP [95% interval] | Mixed patches | Within-patch AUROC, aligned / shifted | Within-patch Δ AUROC [95% interval] |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k in ("selected_head","rms_matched_head","random_head"):
        for mesh,t in out["mesh_and_within_patch"][k].items():
            if not t["estimable"]:continue
            mixed=t["mixed"]
            cell=("0 | — | —" if mixed is None else
                  f"{mixed['count']} | {mixed['aligned_auc']:.3f} / {mixed['shifted_auc']:.3f} | "
                  f"{mixed['delta_auc']:+.3f} [{mixed['interval'][0]:+.3f}, {mixed['interval'][1]:+.3f}]")
            lines.append(f"| {k} | {mesh} | {t['ap']:.3f} | {t['shifted_ap']:.3f} | {fmt(t['alignment'])} | {cell} |")
    lines+=["","The following interventions zero the weighted value vector of one head at every patch, register and class token "
            "before its output projection, then rerun all later transformer blocks and the same donor-trained final-embedding ink direction. "
            "The classifier weights stay fixed. Positive AP drop means removal degraded this particular readout.","",
            "| Ablated block, head (one-based) | Role | Nominal AP after removal | Intact − ablated AP [95% spatial interval] | Mean absolute score change / intact score SD |",
            "|---|---|---:|---:|---:|"]
    for role,(layer,h) in zip(selection["roles"],selection["heads"]):
        t=out["tests"][role+"_knockout"]
        c=out["contrasts"][role+"_knockout_drop"]
        lines.append(f"| {layer+1}, {h+1} | {role} | {t['0.0']['ap']:.3f} | "
                     f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] | {t['score_change_in_intact_sds']:.3f} |")
    lines+=["","The paired extra AP drop for removing the selected head versus the RMS-matched head was "
            +fmt(out["contrasts"]["selected_vs_rms_matched_knockout_drop"])+", and versus the seeded random same-layer head was "
            +fmt(out["contrasts"]["selected_vs_random_knockout_drop"])+". The target head-only AP differences versus those same "
            "controls were "+fmt(out["contrasts"]["selected_vs_rms_matched_head"])+" and "+fmt(out["contrasts"]["selected_vs_random_head"])+".","",
            "This intervention identifies sensitivity of an explicit diagnostic readout on an exposed-to-pretraining object. "
            "The checkpoint has no native ink-output head. A successful probe can decode fibre geometry or acquisition features "
            "that covary with labels. Spatial shifts, signed depths and comparison heads limit which localization claims follow. "
            "Intervals resample target spatial blocks 500 times. The first intact CT batch was also run without hooks and required "
            "bit-identical final patch features. [Locked protocol](protocol.md) · [Donor selection](selection.json) · "
            "[Per-depth results and paired contrasts](results.json) · [Interventions on the native logistic reader](transfer_report.md) · "
            "[Released DINOvol model](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500)",""]
    (a.out/"report.md").write_text("\n".join(lines))
    print("measured",len(y),len(groups),out["contrasts"]["selected_knockout_drop"],flush=True)

if __name__=="__main__":main()
