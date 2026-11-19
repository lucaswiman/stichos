#!/bin/bash
# Whole-region check of carrying label-free tracing updates across regions (xreg_build.py). No training; one process, regions in turn.
# usage: xreg_run.sh r3 r4 ...   -> outputs/scorer_loss/xreg_<region>.txt (and apply/<region>.json)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; X=$S/xreg
for reg in "$@"; do
  if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi; k=$reg; case $reg in r5|r8|r9) k=all;; esac; args=""
  [ $reg != r1 ] && args="$args xr1ref=$S/A2/ls_s0_online_foldA/step100.pt"
  [ $reg != r2 ] && args="$args xr2ref=$S/A2_r2/ls_s0_online_foldA/step100.pt"
  args="$args xmean=$X/others_mean_$k.pt xdf03=$X/others_df03_$k.pt xdf06=$X/others_df06_$k.pt xdf10=$X/others_df10_$k.pt xtop2=$X/others_top2_$k.pt"
  [ $k != all ] && args="$args xdfonly=$X/df_only_$reg.pt xrestonly=$X/rest_only_$reg.pt"
  $P code/scorer_loss/apply_weights.py $args 2>&1 | grep -v Warn > $S/xreg_$reg.txt; echo "done $reg $(date +%H:%M)"; cat $S/xreg_$reg.txt | cut -c1-100
done
