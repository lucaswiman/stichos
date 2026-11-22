"""CPU-only locked evaluation of seen-scroll exposure and donor calibration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_surface import OBJECTS, OUT, block_summary, bootstrap_ap
from transformer_alignment import SHIFTS

ARMS=("neither","only0841","only1447","both","random")
MODES=("head","last")
SEEDS=(0,1,2)
SAMPLES=500
RANDOM_SEED=1804


def paths(root,key):
    arm,mode,seed=key
    base=root/arm/f"{mode}_{seed}"
    return (base.with_suffix(".json"),base.with_name(base.name+"_logits.npy"),
            base.with_name(base.name+"_prob.npy"))


def bin_error(p,y):
    # One bin per fixed probability decile. Endpoint 1 belongs to the final bin.
    b=np.minimum((p*10).astype(np.int64),9)
    return float(np.abs(np.bincount(b,weights=p-y,minlength=10)).sum()/len(y))


def layout(rows,idx):
    keys=[(rows[i]["segment"],rows[i]["y"]//1024,rows[i]["x"]//1024) for i in idx]
    blocks=sorted(set(keys))
    membership=np.array([blocks.index(k) for k in keys])
    n=len(blocks)
    weights=np.random.default_rng(RANDOM_SEED).multinomial(n,np.full(n,1/n),size=SAMPLES)
    return membership,weights


def boot_rate(numerator,denominator,membership,weights):
    nums=np.bincount(membership,weights=numerator,minlength=weights.shape[1])
    dens=np.bincount(membership,weights=denominator,minlength=weights.shape[1])
    totals=weights@dens
    return np.divide(weights@nums,totals,out=np.full(len(weights),np.nan),where=totals!=0)


def align(p,labels,rows,obj,ix,weights):
    y=labels[:,16:48,16:48]
    mask=y[ix]!=0
    truth=y[ix][mask]==2
    aps=[]; boot=[]
    for dy,dx in SHIFTS:
        view=p[:,16+dy:48+dy,16+dx:48+dx]
        aps.append(float(average_precision_score(truth,view[ix][mask])))
        boot.append(bootstrap_ap(block_summary(view,y,rows,obj),weights))
    return dict(aligned=aps[0],shifted=float(np.mean(aps[1:])),per_shift=aps,
                delta=aps[0]-float(np.mean(aps[1:])),n=int(mask.sum()),prevalence=float(truth.mean()),
                boot=boot[0]-np.mean(boot[1:],axis=0))


def analyze(args):
    root,data,key=args
    arm,mode,seed=key
    rec,lf,pf=paths(root,key)
    meta=json.loads(rec.read_text())
    cal=meta.get("calibration",meta)
    slope,intercept,base=(float(cal[k]) for k in ("slope","intercept","donor_prevalence"))
    if (not np.isfinite([slope,intercept,base]).all() or not 0<base<1 or slope<0 or
        not meta["calibration_donor_only"] or not meta["frozen_bytes_unchanged"] or
        meta["frozen_sha256_before"]!=meta["frozen_sha256_after"] or
        abs(base-cal["positive_pixels"]/cal["known_pixels"])>1e-10 or
        set(meta["adapt_indices"])&set(meta["calibration_indices"])):
        raise ValueError(f"Invalid donor calibration: {rec}")
    for path in (lf,pf):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["artifact_sha256"][path.name]:
            raise ValueError(f"Score file differs from its sealed digest: {path}")
    for field,value in (("arm",arm),("mode",mode),("seed",seed)):
        if field in meta and meta[field]!=value:
            raise ValueError(f"{field} mismatch in {rec}")
    rows=json.loads((data/"manifest.json").read_text())["eval"]
    labels=np.load(data/"eval_label.npy",mmap_mode="r")[:,32:96,32:96]
    logits=np.load(lf,mmap_mode="r"); p=np.load(pf,mmap_mode="r")
    if (labels.shape!=(288,64,64) or p.shape!=labels.shape or logits.shape!=p.shape or
        len(rows)!=len(p) or set(np.unique(labels))!={0,1,2} or
        set(r["object"] for r in rows)!=set(OBJECTS)):
        raise ValueError(f"Joint mask, geometry or array shape mismatch: {rec}")
    if (not np.isfinite(logits).all() or not np.isfinite(p).all() or
        p.dtype!=np.float32 or p.min()<0 or p.max()>1):
        raise ValueError(f"Invalid saved probability or logit data: {rec}")
    calibrated=logits.astype(np.float64)*slope+intercept
    max_error=float(np.max(np.abs(expit(calibrated)-p)))
    if max_error>2e-6:
        raise ValueError(f"Donor Platt transform mismatches {pf} by {max_error}")
    out=dict(calibration=dict(**cal,max_probability_discrepancy=max_error),
             identity={k:meta[k] for k in ("donor_sequence_sha256","head_initial_sha256","inputs_sha256","steps",
                                           "adapt_indices","calibration_indices","parameters")},objects={})
    for obj in OBJECTS:
        ix=np.array([i for i,r in enumerate(rows) if r["object"]==obj])
        y=labels[ix]==2; mask=labels[ix]!=0
        truth=y[mask].astype(float)
        prob=p[ix][mask].astype(float)
        errors=np.where(mask,(p[ix].astype(float)-y)**2,0)
        m,w=layout(rows,ix)
        brier_draw=boot_rate(errors.sum((1,2)),mask.sum((1,2)),m,w)
        ap_draw=bootstrap_ap(block_summary(p,labels,rows,obj),w)
        signed=np.where(truth>0,-calibrated[ix][mask],calibrated[ix][mask])
        info=dict(ap=float(average_precision_score(truth,prob)),
                  auc=float(roc_auc_score(truth,prob)),
                  raw_ap=float(average_precision_score(truth,logits[ix][mask])),
                  brier=float(errors.sum()/len(truth)),log_loss=float(np.logaddexp(0,signed).mean()),
                  ece=bin_error(prob,truth),mean_probability=float(prob.mean()),
                  donor_constant_brier=float(np.mean((base-truth)**2)),
                  donor_constant_ece=float(abs(base-truth.mean())),
                  donor_constant_log_loss=float(-np.mean(truth*np.log(base)+(1-truth)*np.log1p(-base))),
                  n=len(truth),blocks=w.shape[1],prevalence=float(truth.mean()),ap_draw=ap_draw,
                  brier_draw=brier_draw)
        if arm=="both":
            info["alignment"]=align(p,labels,rows,obj,ix,w)
        out["objects"][obj]=info
    return key,out


def interval(samples):
    return np.nanquantile(samples,[.025,.975]).tolist()


def contrast(entries,mode,obj,terms):
    out={}
    for metric in ("ap","brier"):
        def value(seed,key):
            return sum(k*entries[arm,mode,seed]["objects"][obj][key] for arm,k in terms)
        deltas=[float(value(s,metric)) for s in SEEDS]
        samples=np.mean([value(s,metric+"_draw") for s in SEEDS],axis=0)
        out[metric]=dict(delta=float(np.mean(deltas)),seeds=deltas,ci95=interval(samples),
                         seeds_improved=sum(d>0 if metric=="ap" else d<0 for d in deltas))
    return out


def assemble(entries,data,run):
    result=dict(manifest_sha256=hashlib.sha256((data/"manifest.json").read_bytes()).hexdigest(),
                scoring=dict(score="donor-calibrated probability",ece_bins=10,resamples=SAMPLES,
                             bootstrap_seed=RANDOM_SEED,core=[32,96],shifts=SHIFTS),
                endpoints={},contrasts={},alignment={},calibrators={})
    for arm in ARMS:
        result["calibrators"][arm]={}
        result["endpoints"][arm]={}
        for mode in MODES:
            cals=[entries[arm,mode,s]["calibration"] for s in SEEDS]
            result["calibrators"][arm][mode]=cals
            vals=result["endpoints"][arm][mode]={}
            for obj in OBJECTS:
                seeds=[entries[arm,mode,s]["objects"][obj] for s in SEEDS]
                keys=[k for k in seeds[0] if k not in ("alignment","ap_draw","brier_draw")]
                vals[obj]={k:float(np.mean([v[k] for v in seeds])) for k in keys}
                vals[obj]["seed_metrics"]=[{k:v[k] for k in keys} for v in seeds]
                if arm=="both":
                    aa=[v["alignment"] for v in seeds]
                    result["alignment"].setdefault(mode,{})[obj]=dict(
                        aligned=float(np.mean([v["aligned"] for v in aa])),
                        shifted=float(np.mean([v["shifted"] for v in aa])),
                        delta=float(np.mean([v["delta"] for v in aa])),
                        ci95=interval(np.mean([v["boot"] for v in aa],axis=0)),
                        seeds=[{k:a for k,a in v.items() if k!="boot"} for v in aa])
    bases=[v["donor_prevalence"] for arm in result["calibrators"].values() for cs in arm.values() for v in cs]
    if max(bases)-min(bases)>1e-8:
        raise ValueError("Donor-only constant differs across identical calibration splits")
    result["donor_prevalence"]=bases[0]
    protocol=json.loads((run/"protocol.json").read_text())
    if (protocol["data_sha256"]["manifest.json"]!=result["manifest_sha256"] or
        protocol["test_objects"]!=list(OBJECTS)):
        raise ValueError("Locked run protocol does not match evaluation manifest")
    for s in SEEDS:
        for field in ("donor_sequence_sha256","head_initial_sha256","inputs_sha256","steps",
                      "adapt_indices","calibration_indices"):
            ids=[entries[a,m,s]["identity"][field] for a in ARMS for m in MODES]
            if any(i!=ids[0] for i in ids):
                raise ValueError(f"Unpaired training {field} in seed {s}")
    first=entries["both","head",0]["identity"]
    result["protocol"]=protocol
    result["adaptation_crops"]=len(first["adapt_indices"])
    result["calibration_crops"]=len(first["calibration_indices"])
    for mode in MODES:
        out=result["contrasts"][mode]={}
        for obj,own,other in [(OBJECTS[0],"only0841","only1447"),(OBJECTS[1],"only1447","only0841")]:
            contrasts={"exposure_other_seen":[("both",1),(other,-1)],
                       "exposure_other_unseen":[(own,1),("neither",-1)],
                       "marginal_own_exposure":[("both",.5),(other,-.5),(own,.5),("neither",-.5)],
                       "interaction":[("both",1),(other,-1),(own,-1),("neither",1)],
                       "both_vs_random":[("both",1),("random",-1)],
                       "neither_vs_random":[("neither",1),("random",-1)]}
            out[obj]={key:contrast(entries,mode,obj,t) for key,t in contrasts.items()}
    return result


def formatted(change):
    lo,hi=change["ci95"]
    return f"{change['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def add_raw_brier(d,data,run):
    rows=json.loads((data/"manifest.json").read_text())["eval"]
    labels=np.load(data/"eval_label.npy",mmap_mode="r")[:,32:96,32:96]
    for arm in ARMS:
        for mode in MODES:
            for seed in SEEDS:
                _,lf,_=paths(run,(arm,mode,seed))
                raw=expit(np.load(lf,mmap_mode="r").astype(np.float64))
                for obj in OBJECTS:
                    ix=[i for i,row in enumerate(rows) if row["object"]==obj]
                    mask=labels[ix]!=0
                    truth=labels[ix][mask]==2
                    info=d["endpoints"][arm][mode][obj]
                    info["seed_metrics"][seed]["raw_brier"]=float(np.mean((raw[ix][mask]-truth)**2))
                    prev=info["prevalence"]
                    info["target_oracle_constant_brier"]=prev*(1-prev)
                    if seed==SEEDS[-1]:
                        info["raw_brier"]=float(np.mean([s["raw_brier"] for s in info["seed_metrics"]]))


def report(d):
    proto=d["protocol"]
    lines=["# Held-out ink predictions after seeing the target scroll's unlabeled CT","",
           f"The {proto['encoder_blocks']}-block volumetric transformer (width {proto['width']}, 8³ tokens) "
           f"received {proto['pretrain_steps']:,} surface-outpainting updates. Four runs exchanged two matched "
           "pretraining slots between reference CT and unlabelled target CT, alongside six common source groups. "
           f"Donor supervision used {d['adaptation_crops']} adaptation crops and {d['calibration_crops']} separate "
           f"calibration crops. Head mode trains the dense head with all encoder weights frozen. Last mode additionally updates "
           f"the last encoder block and final layer normalization. Both use {proto['adaptation_steps']:,} donor updates per seed.","",
           "The target-inclusive model pretrained on eight scrolls, including 192 unlabelled crops each from PHerc0841 "
           "and PHerc1447. Geometric sampling kept each crop at least 256 pixels from the evaluation crops on its chart. "
           "Padded boxes in CT coordinates were disjoint across charts as well, conditional on the mesh registration. "
           "All adaptation and probability calibration marks came from PHerc0814 and PHerc0009B. The head-only model "
           "kept all 2,768,064 encoder weights fixed. The final-block model kept 83.9% fixed. Frozen weights were "
           "verified byte for byte. [Crop and donor split audit](seen_scroll_data/data.json)","",
           "Within each comparison, the two checkpoints use the same donor-labelled adaptation mode and seed. "
           "The primary comparison adds the evaluated scroll to pretraining while keeping the other target scroll present. "
           "The 0841 control is only1447, and the 1447 control is only0841. "
           "AP and AUROC use saved donor-calibrated probabilities. Lower Brier score, log-loss and calibration error are better.","",
           "| Adaptation | Target | ΔAP [95% interval] | Seeds with higher AP | ΔBrier [95% interval] | Seeds with lower Brier |",
           "|---|---|---:|---:|---:|---:|"]
    for mode in MODES:
        for obj in OBJECTS:
            c=d["contrasts"][mode][obj]["exposure_other_seen"]
            lines.append(f"| {mode} | {obj} | {formatted(c['ap'])} | {c['ap']['seeds_improved']}/3 | "
                         f"{formatted(c['brier'])} | {c['brier']['seeds_improved']}/3 |")
    effects=[d["contrasts"][m][o]["exposure_other_seen"] for m in MODES for o in OBJECTS]
    positive=sum(e["ap"]["ci95"][0]>0 for e in effects)
    better=sum(e["brier"]["ci95"][1]<0 for e in effects)
    lines+=["",f"Across the four prespecified target-by-adaptation comparisons, {positive}/4 AP intervals lie wholly "
            f"above zero and {better}/4 Brier intervals lie wholly below zero after adding target CT. "
            "The estimate includes exchanging the matched reference slot for examples from the target object. "
            "The spatial intervals are descriptive across these related comparisons."]
    lines+=["","### Discrimination and calibration","",
            "| Adaptation | SSL exposure | Target | AP | AUROC | Raw Brier | Calibrated Brier | Calibrated log-loss | Calibrated ECE |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        for arm in ("both","only1447","only0841","neither","random"):
            for obj in OBJECTS:
                v=d["endpoints"][arm][mode][obj]
                lines.append(f"| {mode} | {arm} | {obj} | "+" | ".join(
                    f"{v[k]:.4f}" for k in ("ap","auc","raw_brier","brier","log_loss","ece"))+" |")
    lines+=["",f"The constant comparator assigns every pixel the marked donor calibration prevalence "
            f"of {d['donor_prevalence']:.4f}. The descriptive oracle uses the true target prevalence p, giving constant "
            "Brier p(1−p). Only evaluation has access to this value. ECE uses ten fixed equal-width probability bins.","",
            "| Target | Marked pixels | Ink prevalence | Donor constant Brier | Target oracle Brier | Donor constant log-loss | Donor constant ECE |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for obj in OBJECTS:
        v=d["endpoints"]["both"]["head"][obj]
        lines.append(f"| {obj} | {v['n']:,.0f} | {v['prevalence']:.4f} | {v['donor_constant_brier']:.4f} | "
                     f"{v['target_oracle_constant_brier']:.4f} | {v['donor_constant_log_loss']:.4f} | {v['donor_constant_ece']:.4f} |")
    lines+=["","### Factorial exposure controls","",
            "The first contrast adds the target when the other target is absent. The interaction subtracts that contrast "
            "from the primary effect. Both minus random measures the added value of all pretraining under the same donor adaptation.","",
            "| Adaptation | Target | Contrast | ΔAP [95% interval] | ΔBrier [95% interval] |",
            "|---|---|---|---:|---:|"]
    for mode in MODES:
        for obj in OBJECTS:
            cc=d["contrasts"][mode][obj]
            for key,title in (("exposure_other_unseen","Own exposure, other absent"),
                              ("interaction","Interaction"),("both_vs_random","Both − random")):
                c=cc[key];lines.append(f"| {mode} | {obj} | {title} | {formatted(c['ap'])} | {formatted(c['brier'])} |")
    lines+=["","### Within-crop ink alignment","",
            "For the both-target checkpoints, compare the central 32 × 32 pixels of each saved score map with the same "
            "label locations after shifting predictions 16 pixels in each cardinal direction. These shifts preserve phase within the "
            "8 × 8 output grid and avoid synthetic padding. The four shifted AP values get equal weight.","",
            "| Adaptation | Target | Aligned AP | Shifted AP | Difference [95% interval] |",
            "|---|---|---:|---:|---:|"]
    for mode in MODES:
        for obj in OBJECTS:
            a=d["alignment"][mode][obj]
            lines.append(f"| {mode} | {obj} | {a['aligned']:.4f} | {a['shifted']:.4f} | {formatted(a)} |")
    stronger=sum(d["alignment"][m][o]["ci95"][0]>0 for m in MODES for o in OBJECTS)
    transfers=sum(d["contrasts"][m][o]["both_vs_random"]["ap"]["ci95"][0]>0 for m in MODES for o in OBJECTS)
    baseline=sum(d["endpoints"]["both"][m][o]["brier"]<d["endpoints"]["both"][m][o]["donor_constant_brier"]
                 for m in MODES for o in OBJECTS)
    lines+=["",f"For the donor-adapted both-target checkpoints, {stronger}/4 alignment intervals favor the true pixel over "
            f"nearby pixels, {transfers}/4 AP intervals favor the pretrained encoder over supervised adaptation from random "
            f"weights, and {baseline}/4 mean Brier scores beat the donor-only constant. These comparisons test localization, "
            "the contribution of pretraining to donor transfer, and probabilistic accuracy separately."]
    lines+=["","Every full-core endpoint uses the same 288 crops, their 64 × 64 centres and the released certainty masks. "
            "Point estimates average the three fixed training seeds. Paired intervals use 500 spatial-block resamples with "
            "identical block weights across models and seeds. AP resampling uses 1,024 score-quantile bins; Brier uses exact block "
            "sums. Seven blocks contribute to PHerc0841 and seventeen to PHerc1447. These intervals quantify within-scroll "
            "spatial uncertainty. Donor-fitted calibration was applied unchanged and validated against the saved logits. "
            "The random encoder receives donor ink supervision under the same adaptation rules. "
            "[Calibration figure](seen_scroll_calibration.png) · "
            "[Per-seed metrics, calibration coefficients and all paired contrasts](seen_scroll_results.json)",""]
    lines+=["## Probability maps and saved reader","",
            "The two example regions were selected by the number of marks in the less frequent class, before inspecting "
            "predictions. They show the three-seed mean probability beside the registered ink and background annotations. "
            "[Example maps](seen_scroll_examples.png) · [Frozen-encoder checkpoint](seen_scroll_run/both/head_0.pt) · "
            "[Final-block checkpoint](seen_scroll_run/both/last_0.pt)","",
            "From the repository root, the command reads a measured 128 × 128 × 16 CT stack or a batch in "
            "height, width, signed-depth order. It defaults to the seed-0 frozen encoder and applies its saved "
            "donor calibration. The study metrics use each crop's central 64 × 64 pixels.","",
            "```bash",".venv/bin/python -I code/foundation/predict_transformer.py measured_ct.npy ink_probability.npy --probabilities",
            "```","","[Stage the unlabelled regions](../../code/foundation/seen_scroll_data.py) · "
            "[Run pretraining and adaptation](../../code/foundation/seen_scroll.py) · "
            "[Ink fitting and calibration](../../code/foundation/seen_scroll_ink.py)",""]
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,default=OUT)
    p.add_argument("--results-root",type=Path,default=OUT/"seen_scroll_run")
    p.add_argument("--output-root",type=Path,default=OUT)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--watch",action="store_true")
    p.add_argument("--refresh-calibration",action="store_true",help="Add calibration summaries to already verified paired results")
    a=p.parse_args()
    keys=[(arm,mode,s) for arm in ARMS for mode in MODES for s in SEEDS]
    entries={}
    if a.refresh_calibration:
        out=json.loads((a.output_root/"seen_scroll_results.json").read_text())
    else:
        out=None
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        while out is None and len(entries)<len(keys):
            ready=[k for k in keys if k not in entries and all(path.exists() for path in paths(a.results_root,k))]
            for k,result in pool.map(analyze,[(a.results_root,a.data_root,k) for k in ready]):
                entries[k]=result
            if ready:print(f"Validated {len(entries)}/{len(keys)} prediction/calibration sets",flush=True)
            if len(entries)<len(keys):
                if not a.watch:raise FileNotFoundError(f"Incomplete output: {[k for k in keys if k not in entries]}")
                time.sleep(10)
    if out is None:
        out=assemble(entries,a.data_root,a.results_root)
    add_raw_brier(out,a.data_root,a.results_root)
    for filename,content in (("seen_scroll_results.md",report(out)),
                             ("seen_scroll_results.json",json.dumps(out,indent=2,allow_nan=False))):
        path=a.output_root/filename;tmp=path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(content);tmp.replace(path)
    print(a.output_root/"seen_scroll_results.md",flush=True)

if __name__=="__main__":
    main()
