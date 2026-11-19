#!/bin/bash
# Arrangement contrast as the handwriting gradient (2026-11-19): raise the letter model's response on the frame as it is, relative to the
# same frame with the ink model's tiles shuffled (a2_adapt.py --lsarr). Left half adapted, right half untouched.
#   arr      : arrangement contrast alone
#   arranch  : arrangement contrast + ink anchor on the other scrolls' hand labels (the user's proposal)
# usage: arr_run.sh LETTERSEG_TAG SEED r1 r2 ...     (ARR_ARMS="arr arranch ..." to choose)
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss; T=$1; SEED=$2; shift 2
for reg in "$@"; do
  if [ $reg = r1 ]; then unset A2_REGION; A=$S/A2; else export A2_REGION=$reg; A=$S/A2_$reg; fi; args=""
  run() { name=$1; shift; arm=ls_s${SEED}_${name}_$T; [ -f $A/$arm/step100.pt ] || $P code/scorer_loss/a2_adapt.py --loss ls --seed $SEED --lstag $T --tag _${name}_$T --lsctr 0 --lscert 0 "$@" > $A/train_$arm.txt 2>&1; args="$args ${name}_s$SEED=$A/$arm/step100.pt"; }
  for arm in ${ARR_ARMS:-arr arranch}; do
    case $arm in
      arr) run arr --lsarr 1;;
      arranch) run arranch --lsarr 1 --anch 1;;
      arr4) run arr4 --lsarr 1 --lsarrn 4 --nfr 2;;
      arrlab) run arrlab --lsarr 1 --lslab 1;;
    esac
  done
  ANCH_TAG=_arr $P code/scorer_loss/anch_eval.py $args >> $S/arr_$reg.txt 2>&1; echo "done $reg $(date +%H:%M)"; tail -n 3 $S/arr_$reg.txt
done
