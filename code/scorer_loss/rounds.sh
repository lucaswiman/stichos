#!/bin/bash
# Rounds of label-free tracing on Scroll 1 (2026-11-19). Round RD starts every region from the same weights (START = the mean of the previous
# round's six updates), traces the left half of six regions with the letter model (no labels, a2_adapt.py --lslab 1), averages the six results,
# and scores: the three regions that are never traced (r5, r8, r9) and the six traced ones (truth agreement + label-free arrangement contrast).
# usage: rounds.sh RD START.pt     e.g. rounds.sh 2 outputs/scorer_loss/xreg/others_mean_all.pt   -> outputs/scorer_loss/rounds_rd<RD>.txt
# (from round 3 on: START = the candidate with the highest arrangement contrast so far; every new update u<RD>_<r>, the start and the mean are
#  scored on all nine regions, so judge_pick-style selection can continue. Round 2 was run with an earlier, smaller scoring step.)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; X=$S/xreg; RD=$1; START=$2; EXTRA=${EXTRA:-}   # EXTRA: more a2_adapt.py options for every tracing run of this round, e.g. EXTRA="--lsgate 0.5"
cp $START $X/rd${RD}_start.pt; $P code/scorer_loss/mk_round.py $X/rd${RD}_start.pt $START
export A2_CKPT=$PWD/$X/rd${RD}_start_full.pt; files=""
for reg in r1 r2 r7 r3 r4 r6; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; arm=ls_s0_rd${RD}_$T
  [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss ls --seed 0 --lstag $T --tag _rd${RD}_$T --lsctr 0 --lscert 0 --lslab 1 $EXTRA > $A/train_$arm.txt 2>&1
  files="$files $A/$arm/step100.pt"; echo "traced $reg $(date +%H:%M)"
done
unset A2_CKPT
$P code/scorer_loss/mk_round.py $X/rd${RD}_mean.pt $files
args="rd${RD}start=$START rd${RD}mean=$X/rd${RD}_mean.pt"
for r in r1 r2 r7 r3 r4 r6; do T=foldA; case $r in r3|r4|r6) T=foldB;; esac; A=$S/A2_$r; [ $r = r1 ] && A=$S/A2; args="$args u${RD}_$r=$A/ls_s0_rd${RD}_$T/step100.pt"; done
for reg in r5 r8 r9 r1 r2 r7 r3 r4 r6; do
  T=foldA; case $reg in r3|r4|r6) T=foldB;; esac
  if [ $reg = r1 ]; then unset A2_REGION; else export A2_REGION=$reg; fi
  $P code/scorer_loss/round_eval.py $T $args 2>&1 | grep -v "Warn\|vv = " >> $S/rounds_rd$RD.txt
done
echo "done round $RD $(date +%H:%M)"
