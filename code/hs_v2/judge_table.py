import json, os
D = "/home/lucaswiman/personal/scrollprize/outputs/hs_v2/ens"
rows = ["OLD_ABCF", "NEW_ABCFIJ", "NEW_ABCFKL", "NEW_ABCFIJKL", "NEW_ABFJK", "HN_IJKL", "single_C_realbg", "single_F_curriculum_center", "single_I_realbg_hn", "single_J_center_hn", "single_K_center_hnlite", "single_L_realbg_hnlite"]
L = ["| ensemble | S1 acc n=60 (noTTA / TTA) | T crop | C crop | judge AUC real vs shuffled / mirror-asym / blank / blob-blank | accept@0.5 real / shuffled / mirror-asym | mirror-asym letter rate (noTTA / TTA) | shuffled letter rate |", "|---|---|---|---|---|---|---|---|"]
for n in rows:
    d = json.load(open(f"{D}/{n}/results.json")); J = d["judge"]; a = J["accept@0.5"]
    L.append(f"| {n} | {d['all_s1_acc']} / {d['all_s1_acc_tta']} | {d['reg_Τ']} | {d['reg_Σ']} | {J['auc_real_vs_shuffled']} / {J['auc_real_vs_mirror_asym']} / {J['auc_real_vs_blank']} / {J['auc_real_vs_blobblank']} | {a['real']} / {a['shuffled']} / {a['mirror_asym']} | {d['mirror_asym_letter_rate']} / {d['mirror_asym_letter_rate_tta']} | {d['shuffled_letter_rate']} |")
open(f"{D}/../judge_table.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
