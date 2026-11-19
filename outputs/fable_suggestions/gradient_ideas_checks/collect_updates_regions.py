"""Second collection: runs on regions 1-7 scored through apply/<region>.json (whole-region agreement change), step-100 deltas."""
import torch, json, os, numpy as np, re
R="/home/lucaswiman/personal/scrollprize"; S=f"{R}/outputs/scorer_loss"; out="/home/lucaswiman/personal/scrollprize/outputs/fable_suggestions/gradient_ideas_checks"
b=torch.load(f"{R}/outputs/scoring_eval/L3/ckpt/main/step01200.pt",map_location="cpu",weights_only=True)["model"]
keys=json.load(open(f"{out}/deltas.json"))["keys"]; base=torch.cat([b[k].float().flatten() for k in keys]).numpy()
MAP={"own_10_letters":["oracle_s0_n10"],"own_whole_half":["oracle_s0_nall"],"own_3_letters":["oracle_s0_n3","oracle_s1_n3"],"own_1_letter":["oracle_s0_n1","oracle_s1_n1"],
"own_i5cons":["i5_s0_cons"],"own_i5":["i5_s0"],"own_pl":["pl_s0"],"wtl_score_trace_10":["oracle_s0_pscore_n10"],"wtl_score_confirm_10":["oracle_s0_pscore_lconfirm_n10"],"wtl_rand_trace_10":["oracle_s0_prand_n10"],
"wtl_rand_confirm_10":["oracle_s0_prand_lconfirm_n10"],"wtl_score_trace_3":["oracle_s0_pscore_n3"],"wtl_score_confirm_3":["oracle_s0_pscore_lconfirm_n3"],"wtl_all_confirm":["oracle_s0_lconfirm_nall"],
"loop1_foldA":["oracle_s0_loop1_foldA"],"loop1_foldA_s1":["oracle_s1_loop1_foldA"],"loop1_foldA_s2":["oracle_s2_loop1_foldA"],"ls_grad_foldA":["ls_s0_grad_foldA"],"ls_graddiv_foldA":["ls_s0_graddiv_foldA"],
"ls_online_foldA":["ls_s0_online_foldA"],"ls_online_foldA_s1":["ls_s1_online_foldA"],"ls_all_foldA":["ls_s0_all_foldA"],"ls_fdiv_foldA":["ls_s0_fdiv_foldA"],"ls_fdivlab_foldA":["ls_s0_fdivlab_foldA"],"ls_fdivonly_foldA":["ls_s0_fdivonly_foldA"],
"ls_strict_foldA":["oracle_s0_lsstrict_foldA"],"ls_xsq_xs3":["oracle_s0_lsxsq_xs3"],"ls_xsand_xs3":["oracle_s0_lsxsand_xs3"],"static_foldB_s0":["oracle_s0_loop1_foldB"],"static_foldB_s1":["oracle_s1_loop1_foldB"],"static_foldB_s2":["oracle_s2_loop1_foldB"],
"refreshed_foldB_s0":["ls_s0_online_foldB"],"ref_pplp_realpairs":["pplp_s0_realpairs"],"ref_pplf_realpairs":["pplf_s0_realpairs"],"ref_pplp_plantedx":["pplp_s0_plantedx"]}
KIND={"own_10_letters":"labels","own_whole_half":"labels","own_3_letters":"labels","own_1_letter":"labels1","wtl_score_trace_10":"labels","wtl_rand_trace_10":"labels","wtl_score_trace_3":"labels",
"wtl_score_confirm_10":"confirm","wtl_rand_confirm_10":"confirm","wtl_score_confirm_3":"confirm","wtl_all_confirm":"confirm","own_i5cons":"i5+anchor","own_i5":"i5","own_pl":"pseudo",
"loop1_foldA":"traces","loop1_foldA_s1":"traces","loop1_foldA_s2":"traces","static_foldB_s0":"traces","static_foldB_s1":"traces","static_foldB_s2":"traces","ls_online_foldA":"traces_online","ls_online_foldA_s1":"traces_online","refreshed_foldB_s0":"traces_online",
"ls_grad_foldA":"lsgrad","ls_graddiv_foldA":"lsgrad","ls_all_foldA":"lsgrad","ls_fdiv_foldA":"lsgrad","ls_fdivlab_foldA":"lsgrad","ls_fdivonly_foldA":"lsgrad","ls_strict_foldA":"traces","ls_xsq_xs3":"xs","ls_xsand_xs3":"xs",
"ref_pplp_realpairs":"refiner","ref_pplf_realpairs":"refiner","ref_pplp_plantedx":"planted"}
rows=[]; D=[]
for r in ["r1","r2","r3","r4","r5","r6","r7"]:
    f=f"{S}/apply/{r}.json"
    if not os.path.exists(f): continue
    d=json.load(open(f)); s=d["start"]["all"]; A=f"{S}/A2" if r=="r1" else f"{S}/A2_{r}"
    for name,dirs in MAP.items():
        if name not in d: continue
        runs=d[name].get("runs",[d[name]["all"]])
        if len(runs)!=len(dirs): continue
        for dn,val in zip(dirs,runs):
            p=f"{A}/{dn}/step100.pt"
            if not os.path.exists(p): continue
            sd=torch.load(p,map_location="cpu")
            if list(sd.keys())!=keys: continue
            v=torch.cat([sd[k].float().flatten() for k in keys]).numpy()-base
            rows.append(dict(reg=r,run=dn,name=name,kind=KIND[name],dag=val-s,start=s)); D.append(v.astype(np.float32))
D=np.stack(D); np.save(f"{out}/deltas2.npy",D); json.dump(rows,open(f"{out}/deltas2.json","w")); print(D.shape)
import collections; print(collections.Counter(r["kind"] for r in rows)); print(collections.Counter(r["reg"] for r in rows))
