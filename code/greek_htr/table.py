import json, glob, sys
R = "/home/lucaswiman/personal/scrollprize/outputs/greek_htr/runs"
fn = sys.argv[1] if len(sys.argv) > 1 else "results.json"
print("| variant | papyrus val clean / L0.5 / L1.0 | T | C | Scroll1 acc (n=60) no-TTA / TTA | high-conf acc | blank / blob-blank letter rate | shuffled letter rate | mirrored-asym letter rate / mirror->same label | conf correct/wrong |")
print("|---|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{R}/*/{fn}")):
    r = json.load(open(f)); n = f.split("/")[-2]
    if n in ("smoke",): continue
    g = lambda k: r.get(k, "-")
    print(f"| {n} | {g('val_clean')} / {g('val_L0.5')} / {g('val_L1.0')} | {g('reg_Τ')} ; tta {g('reg_Τ_tta')} | {g('reg_Σ')} | {g('all_s1_acc')} / {g('all_s1_acc_tta')} | {g('all_s1_acc_highconf')} | {g('blank_letter_rate')} / {g('blobblank_letter_rate')} | {g('shuffled_letter_rate')} | {g('mirror_asym_letter_rate')} / {g('mirror_asym_same_label')} | {g('real_mean_conf_correct')}/{g('real_mean_conf_wrong')} |")
