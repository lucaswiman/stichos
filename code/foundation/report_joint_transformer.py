"""CPU-only paired analysis of joint transformer transfer on locked ink pixels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0,str(Path(__file__).resolve().parent))
from report_surface import OBJECTS, block_summary, bootstrap_ap

MODELS=("plain","nested")
ARMS=("joint","scratch","matched")
BUDGETS=("low","full")
SEEDS=(0,1,2)
RESAMPLES=500
DEFAULT_OUT=Path(__file__).resolve().parents[2]/"outputs/foundation"


def task_paths(root,key):
    model,arm,budget,seed=key
    base=root/f"joint_{model}_run"/f"{arm}_{seed}_{budget}_tune"
    return base.with_suffix(".json"),base.with_name(base.name+"_scores.npy")


def analyze(args):
    root,data_root,key=args
    record_path,scores_path=task_paths(root,key)
    record=json.loads(record_path.read_text())
    model,arm,budget,seed=key
    if (record["arm"],record["seed"],record["low"],record["batch"])!=(arm,seed,budget=="low",8):
        raise ValueError(f"Record metadata mismatch: {record_path}")
    if record["base_steps"]!=400 or record["steps"]<400 or record["frozen"]:
        raise ValueError(f"Unexpected transfer protocol: {record_path}")
    rows=json.loads((data_root/"manifest.json").read_text())["eval"]
    labels=np.load(data_root/"eval_label.npy",mmap_mode="r")[:,32:96,32:96]
    scores=np.load(scores_path,mmap_mode="r")
    if labels.shape!=scores.shape or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores: {scores_path}")
    result={}
    for obj in OBJECTS:
        idx=[i for i,r in enumerate(rows) if r["object"]==obj]
        lab=labels[idx]
        use=lab!=0
        y=lab[use]==2
        p=scores[idx][use]
        ap=float(average_precision_score(y,p)); auc=float(roc_auc_score(y,p))
        saved=record["metrics"][obj]
        if max(abs(ap-saved["ap"]),abs(auc-saved["auc"]))>1e-6 or saved["n"]!=len(y):
            raise ValueError(f"Metric verification failed: {key}, {obj}")
        h=block_summary(scores,labels,rows,obj)
        n=len(h)
        weights=np.random.default_rng(1804).multinomial(n,np.full(n,1/n),size=RESAMPLES)
        result[obj]=dict(ap=ap,auc=auc,prevalence=float(y.mean()),n=len(y),blocks=n,
                         bootstrap=bootstrap_ap(h,weights))
    return key,result


def compare(entries,budget,terms):
    """Paired AP contrast, averaging seeds after taking within-location contrasts."""
    out={}
    for obj in OBJECTS:
        changes=[]
        samples=[]
        for seed in SEEDS:
            d=sum(coef*entries[model,arm,budget,seed][obj]["ap"] for model,arm,coef in terms)
            sim=sum(coef*entries[model,arm,budget,seed][obj]["bootstrap"] for model,arm,coef in terms)
            changes.append(d); samples.append(sim)
        spatial=np.mean(samples,axis=0)
        out[obj]=dict(mean=float(np.mean(changes)),seed=changes,
                      interval=np.nanquantile(spatial,[.025,.975]).tolist())
    out["macro_mean"]=float(np.mean([out[obj]["mean"] for obj in OBJECTS]))
    return out


def assemble(entries,root,data_root):
    fingerprint=hashlib.sha256((data_root/"manifest.json").read_bytes()).hexdigest()
    out=dict(manifest_sha256=fingerprint,bootstrap_seed=1804,resamples=RESAMPLES,models={},between={})
    for model in MODELS:
        folder=root/f"joint_{model}_run"
        proto=json.loads((folder/"protocol.json").read_text())
        if proto["manifest_sha256"]!=fingerprint or proto["model"]!=model or proto["pretrain_steps"]!=3200:
            raise ValueError(f"Invalid protocol in {folder}")
        block={"protocol":proto,"endpoints":{},"comparisons":{}}
        out["models"][model]=block
        block["source_validation"]=[json.loads((folder/f"joint_{s}_ssl.json").read_text()) for s in SEEDS]
        for budget in BUDGETS:
            block["endpoints"][budget]={}
            for arm in ARMS:
                stats={}
                for obj in OBJECTS:
                    vals=[entries[model,arm,budget,s][obj] for s in SEEDS]
                    stats[obj]={k:float(np.mean([v[k] for v in vals])) for k in ("ap","auc")}
                    stats[obj]["seed_ap"]=[v["ap"] for v in vals]
                    stats[obj]["seed_auc"]=[v["auc"] for v in vals]
                    stats[obj]["n"]=vals[0]["n"];stats[obj]["blocks"]=vals[0]["blocks"]
                    stats[obj]["prevalence"]=vals[0]["prevalence"]
                block["endpoints"][budget][arm]=stats
            block["comparisons"][budget]={ref:compare(entries,budget,[(model,"joint",1),(model,ref,-1)])
                                          for ref in ("scratch","matched")}
        low=block["comparisons"]["low"]["scratch"]; full=block["comparisons"]["full"]["scratch"]
        wins=sum(all(low[o]["seed"][s]>0 for o in OBJECTS) for s in SEEDS)
        block["gate"]=dict(low_macro_gain=low["macro_mean"],both_scrolls_positive=all(low[o]["mean"]>0 for o in OBJECTS),
                           paired_seed_wins=wins,worst_full_change=min(full[o]["mean"] for o in OBJECTS))
        g=block["gate"]
        g["pass"]=bool(g["low_macro_gain"]>=.02 and g["both_scrolls_positive"]
                       and wins>=2 and g["worst_full_change"]>=-.01)
    for budget in BUDGETS:
        out["between"][budget]={}
        for arm in ARMS:
            out["between"][budget][arm]=compare(entries,budget,[("nested",arm,1),("plain",arm,-1)])
        out["between"][budget]["interaction"]=compare(entries,budget,[
            ("nested","joint",1),("nested","scratch",-1),("plain","joint",-1),("plain","scratch",1)])
    return out


def text_report(out):
    lines=["# Joint masked pretraining of volumetric transformers","",
           "Both tokenizers used the same six global attention blocks (width 192, six heads) and 8³ parent lattice. "
           "The plain tokenizer linearly projects 512 measured voxel values. The nested tokenizer embeds eight 4³ children "
           "inside each visible parent, applies one local four-head transformer block at width 48, then merges the ordered children. "
           "The shared decoder uses distance-biased attention to the nearest 16 observed parent features. "
           "Each seed alternated 1,600 cube-centre and 1,600 sheet-outpainting updates. "
           "Each downstream model was fully fine-tuned on PHerc0814 and PHerc0009B donor labels.","",
           "| Tokenizer | Initialization | Low AP 0841 / 1447 | Full AP 0841 / 1447 | Low AUROC 0841 / 1447 | Full AUROC 0841 / 1447 |",
           "|---|---|---:|---:|---:|---:|"]
    for m,b in out["models"].items():
        for arm in ARMS:
            cells=[" / ".join(f"{b['endpoints'][budget][arm][o][metric]:.3f}" for o in OBJECTS)
                   for metric in ("ap","auc") for budget in BUDGETS]
            lines.append(f"| {m} | {arm} | "+" | ".join(cells)+" |")
    lines+=["","Entries are equal-seed means. Ordinary scratch used the same 400 ink updates. Matched scratch extended each fresh "
            "encoder's supervised training by its architecture- and seed-specific pretraining wall time on the RTX 4060. "
            "The limited-label fit used one segment from each donor. Full supervision used ten segments per donor.","",
            "| Paired AP contrast | Labels | Δ 0841 [95% interval] | Δ 1447 [95% interval] | Mean Δ |",
            "|---|---|---:|---:|---:|"]
    def row(name,level,c):
        cells=[f"{c[o]['mean']:+.3f} [{c[o]['interval'][0]:+.3f}, {c[o]['interval'][1]:+.3f}]" for o in OBJECTS]
        return f"| {name} | {level} | "+" | ".join(cells)+f" | {c['macro_mean']:+.3f} |"
    for m in MODELS:
        for ref in ("scratch","matched"):
            for level in BUDGETS:
                lines.append(row(f"{m} joint − {ref}",level,out["models"][m]["comparisons"][level][ref]))
    for level in BUDGETS:
        lines.append(row("Nested − plain, joint",level,out["between"][level]["joint"]))
        lines.append(row("Difference in joint gains over scratch",level,out["between"][level]["interaction"]))
    lines+=["","The last contrast subtracts the two initialization-specific scratch baselines before comparing tokenizers. "
            "Every spatial replicate uses identical resampled blocks across the terms and seeds of a contrast. Exact point estimates pool "
            "certainty-marked pixels within each object. Approximate intervals use 500 block resamples and 1,024 score-quantile bins. "
            "The seven PHerc0841 and seventeen PHerc1447 blocks describe uncertainty within these labelled locations.","",
            "| Tokenizer | Low macro gain | Both objects improve | Seeds improving both | Worst full change | Scale-up gate |",
            "|---|---:|---|---:|---:|---|"]
    for m in MODELS:
        g=out["models"][m]["gate"]
        lines.append(f"| {m} | {g['low_macro_gain']:+.3f} | {'yes' if g['both_scrolls_positive'] else 'no'} | "
                     f"{g['paired_seed_wins']}/3 | {g['worst_full_change']:+.3f} | {'Pass' if g['pass'] else 'Fail'} |")
    lines+=["","The gate requires at least +0.02 low-label macro AP over scratch, positive change on both objects, "
            "gains on both in at least two seeds, and at most 0.01 full-label AP loss on either object.","",
            "| Tokenizer | Source holdout task | Reconstruction loss | Wrong context | Zero prediction | Nearest parent |",
            "|---|---|---:|---:|---:|---:|"]
    for m in MODELS:
        checks=out["models"][m]["source_validation"]
        for arm in ("cube","outpaint"):
            vals=[np.mean([c["validation"][arm][k] for c in checks])
                  for k in ("validation_loss","wrong_context_loss","zero_loss","nearest_loss")]
            lines.append(f"| {m} | {arm} | "+" | ".join(f"{v:.3f}" for v in vals)+" |")
    lines+=["","Lower reconstruction loss is better. These losses use held-out source CT. "
            "The endpoint and contrast values, source validations and protocols are in the accompanying JSON. "
            "[Measurements](joint_transformer.json)",""]
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,default=DEFAULT_OUT)
    p.add_argument("--results-root",type=Path,default=DEFAULT_OUT)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--watch",action="store_true",help="Process sealed prediction files while training continues")
    args=p.parse_args()
    keys=[(m,a,b,s) for m in MODELS for a in ARMS for b in BUDGETS for s in SEEDS]
    entries={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while len(entries)<len(keys):
            available=[k for k in keys if k not in entries and all(f.is_file() for f in task_paths(args.results_root,k))]
            for k,val in pool.map(analyze,[(args.results_root,args.data_root,k) for k in available]):
                entries[k]=val
            if available:
                print(f"Verified {len(entries)}/{len(keys)} seed/budget/model rows on CPU",flush=True)
            if len(entries)<len(keys):
                if not args.watch:
                    raise FileNotFoundError(f"Missing completed rows: {[k for k in keys if k not in entries]}")
                time.sleep(10)
    summary=assemble(entries,args.results_root,args.data_root)
    for name,content in (("joint_transformer.json",json.dumps(summary,indent=2,allow_nan=False)),
                         ("joint_transformer.md",text_report(summary))):
        path=args.results_root/name
        tmp=path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(content);tmp.replace(path)
    print({m:summary["models"][m]["gate"] for m in MODELS},flush=True)

if __name__=="__main__":
    main()
