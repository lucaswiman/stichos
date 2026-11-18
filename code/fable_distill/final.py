"""Fine-tune on all three pair sets with the config picked by the inner split (res/inner_ALL.json) -> outputs/fable_distill/d2_ft/fold{k}.pt"""
import sys, os, json, torch; sys.path.insert(0, "/home/lucaswiman/personal/scrollprize/code/fable_distill")
from ftlib import *
b = json.load(open(f"{OD}/res/inner_ALL.json"))["best"]; lr, st = b.split("_"); lr, st = float(lr), int(st); print("config", lr, st)
ms = finetune(cat_pairs([pairs(s) for s in SETS]), lr, st, 0, nb_pairs=8, nb_lg=16); os.makedirs(f"{OD}/d2_ft", exist_ok=True)
for k, m in enumerate(ms): torch.save(m.state_dict(), f"{OD}/d2_ft/fold{k}.pt")
d = {s: predict_pairs(ms, pairs(s)) for s in SETS}
for s in SETS: print(s, "in-sample", metrics(d[s], pairs(s)))
