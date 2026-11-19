#!/bin/bash
# Where-to-look closed loop (a2_adapt.py --place/--lab): can the handwriting scorer choose the spots a person labels, and how much is a yes/no
# on the map's own strokes worth compared with tracing letters? Per region (left half adapted, right half untouched), seed 0:
#   10 boxes: scorer-placed or random, traced or confirm-only; 3 boxes: scorer-placed, traced or confirm-only; whole half confirm-only.
# Compare with nine_run.sh part B (boxes placed on known text, traced). usage: wtl_run.sh r1 r2 ...
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
for reg in "$@"; do
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; args=""
  run() { name=$1; arm=$2; shift 2; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss oracle --seed 0 "$@" > $A/train_$arm.txt 2>&1; [ -f $A/$arm/step100.pt ] && args="$args $name=$A/$arm/step100.pt"; }
  run wtl_score_trace_10 oracle_s0_pscore_n10 --nlet 10 --place score
  run wtl_score_confirm_10 oracle_s0_pscore_lconfirm_n10 --nlet 10 --place score --lab confirm
  run wtl_rand_trace_10 oracle_s0_prand_n10 --nlet 10 --place rand
  run wtl_rand_confirm_10 oracle_s0_prand_lconfirm_n10 --nlet 10 --place rand --lab confirm
  run wtl_score_trace_3 oracle_s0_pscore_n3 --nlet 3 --place score
  run wtl_score_confirm_3 oracle_s0_pscore_lconfirm_n3 --nlet 3 --place score --lab confirm
  run wtl_all_confirm oracle_s0_lconfirm_nall --nlet -1 --lab confirm
  $P code/scorer_loss/apply_weights.py $args >> $S/wtl_$reg.txt 2>&1; echo "done $reg $(date +%H:%M)" >> $S/wtl_progress.txt
done
