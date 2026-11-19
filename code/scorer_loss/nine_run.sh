#!/bin/bash
# Nine-region study, region list as arguments (usage: nine_run.sh r2 r3 ...; WAITPID=<pid> waits for a run already in flight)
# Nine-region study (regions r1..r9 of Scroll 1 segment 20230702185753; r3-r9 downloaded by more_regions.sh). Resumable; waits for each region.
#  A. how far do region 1's fixes carry: its hand-label weights (3 letters), handwriting-gradient weights and pseudo-label weights applied to every region
#  B. how many confirmed letters does a region need: simulated labels from the standard map, K = 1, 3, 10 letter boxes and the whole half
#  C. label-free recipes on every region (one seed each): handwriting gradient with and without the coarse-agreement anchor, pseudo-labels
# All scored against the dense reference by apply_weights.py -> outputs/scorer_loss/apply/<region>.json
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; A1=$S/A2
[ -n "$WAITPID" ] && while kill -0 $WAITPID 2>/dev/null; do sleep 5; done
for reg in "$@"; do
  pd=$S/pilot_$reg; [ $reg = r1 ] && pd=$S/pilot; while [ ! -f $pd/s1_ds4_lab.npz ] || { [ $reg != r1 ] && [ ! -f $pd/canon.npy ]; }; do sleep 30; done
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; mkdir -p $A
  $P code/scorer_loss/apply_weights.py labels3_from_r1=$A1/oracle_s0/step100.pt i5cons_from_r1=$A1/i5_s0_cons/step100.pt+$A1/i5_s1_cons/step100.pt+$A1/i5_s2_cons/step100.pt+$A1/i5_s3_cons/step100.pt i5_from_r1=$A1/i5_s0/step100.pt+$A1/i5_s1/step100.pt+$A1/i5_s2/step100.pt pl_from_r1=$A1/pl_s0/step100.pt+$A1/pl_s1/step100.pt >> $S/nine_$reg.txt 2>&1
  for K in 1 3 10 -1; do n=$K; [ $K = -1 ] && n=all; for seed in 0 1; do [ $seed = 1 ] && [ $K != 1 ] && [ $K != 3 ] && continue
    [ -f $A/oracle_s${seed}_n$n/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss oracle --nlet $K --seed $seed > $A/train_oracle_s${seed}_n$n.txt 2>&1; done; done
  $P code/scorer_loss/apply_weights.py own_1_letter=$A/oracle_s0_n1/step100.pt+$A/oracle_s1_n1/step100.pt own_3_letters=$A/oracle_s0_n3/step100.pt+$A/oracle_s1_n3/step100.pt own_10_letters=$A/oracle_s0_n10/step100.pt own_whole_half=$A/oracle_s0_nall/step100.pt >> $S/nine_$reg.txt 2>&1
  [ -f $A/i5_s0_cons/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss i5 --cons 3 --tag _cons --seed 0 > $A/train_i5_s0_cons.txt 2>&1
  [ -f $A/i5_s0/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss i5 --seed 0 > $A/train_i5_s0.txt 2>&1
  [ -f $A/pl_s0/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss pl --seed 0 > $A/train_pl_s0.txt 2>&1
  $P code/scorer_loss/apply_weights.py own_i5cons=$A/i5_s0_cons/step100.pt own_i5=$A/i5_s0/step100.pt own_pl=$A/pl_s0/step100.pt >> $S/nine_$reg.txt 2>&1
  echo "done $reg $(date +%H:%M)" >> $S/nine_progress.txt
done
