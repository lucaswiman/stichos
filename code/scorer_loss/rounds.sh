#!/bin/bash
# Rounds of label-free tracing on Scroll 1 (2026-11-19). Round RD starts every region from the same weights (START = the mean of the previous
# round's six updates), traces the left half of six regions with the letter model (no labels, a2_adapt.py --lslab 1), averages the six results,
# and scores: the three regions that are never traced (r5, r8, r9) and the six traced ones (truth agreement + label-free arrangement contrast).
# usage: rounds.sh RD START.pt     e.g. rounds.sh 2 outputs/scorer_loss/xreg/others_mean_all.pt   -> outputs/scorer_loss/rounds_rd<RD>.txt
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; X=$S/xreg; RD=$1; START=$2; PRV=$((RD-1))
cp $START $X/rd${RD}_start.pt; $P code/scorer_loss/mk_round.py $X/rd${RD}_start.pt $START
export A2_CKPT=$PWD/$X/rd${RD}_start_full.pt; files=""
for reg in r1 r2 r7 r3 r4 r6; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; arm=ls_s0_rd${RD}_$T
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss ls --seed 0 --lstag $T --tag _rd${RD}_$T --lsctr 0 --lscert 0 --lslab 1 > $A/train_$arm.txt 2>&1
  files="$files $A/$arm/step100.pt"; echo "traced $reg $(date +%H:%M)"
done
unset A2_CKPT
$P code/scorer_loss/mk_round.py $X/rd${RD}_mean.pt $files
for reg in r5 r8 r9; do
  export A2_REGION=$reg
  $P code/scorer_loss/round_eval.py none rd${PRV}mean=$START rd${RD}mean=$X/rd${RD}_mean.pt rd${RD}r1=$S/A2/ls_s0_rd${RD}_foldA/step100.pt rd${RD}r3=$S/A2_r3/ls_s0_rd${RD}_foldB/step100.pt 2>&1 | grep -v "Warn\|vv = " >> $S/rounds_rd$RD.txt
done
for reg in r1 r2 r7 r3 r4 r6; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi
  $P code/scorer_loss/round_eval.py $T rd${PRV}mean=$START rd${RD}mean=$X/rd${RD}_mean.pt rd${RD}own=$A/ls_s0_rd${RD}_$T/step100.pt 2>&1 | grep -v "Warn\|vv = " >> $S/rounds_rd$RD.txt
done
echo "done round $RD $(date +%H:%M)"
