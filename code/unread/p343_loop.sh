#!/bin/bash
# PHerc. 343 (unread scroll; the one unread scroll where our weak model already shows letter structure, section 31): the label-free tracing
# loop from the weak model. Sections q1 / q2 = left / right 3 cm of segment w047-w048. Each run traces ONE whole section (--full), 150 steps,
# checkpoints at 50 / 100 / 150; variants: gated = the final Scroll 1 recipe (--gate 0.5 --and 0.5), plain (--gate 1 --and 0); 2 seeds.
# Every checkpoint and the weak start are scored on BOTH sections (unread_eval.py): arrangement contrast (label-free) and agreement with the
# published argus-v3 map (reference only). The judgement uses the section a run did NOT trace. -> outputs/scorer_loss/p343_loop.txt, unread/q<k>.json
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"; S=outputs/scorer_loss
run() { v=$2; [ $v = gated ] && ex="--gate 0.5 --and 0.5" || ex="--gate 1.0 --and 0"; [ -f $S/pool/p343_$1_${v}_s$3/step150.pt ] || $P code/scorer_loss/pool_trace.py --tag p343_$1_${v}_s$3 --regions $1 --full --steps 150 --ck 50,100,150 $ex --seed $3 > $S/pool_p343_$1_${v}_s$3.log 2>&1; }
run q1 gated 0 & run q2 gated 0 & run q1 plain 0 & wait; run q2 plain 0 & run q1 gated 1 & run q2 gated 1 & wait; run q1 plain 1 & run q2 plain 1 & wait; echo "trained $(date +%H:%M)" >> $S/p343_loop.txt
a="weak=start"; for r in q1 q2; do for v in gated plain; do for sd in 0 1; do for st in 050 100 150; do a="$a ${r}${v}${sd}_$st=$S/pool/p343_${r}_${v}_s$sd/step$st.pt"; done; done; done; done
for reg in q1 q2; do A2_REGION=$reg $P code/unread/unread_eval.py $a 2>&1 | grep -v "Warn\|warn\|vv = " >> $S/p343_loop.txt; done; echo "done $(date +%H:%M)" >> $S/p343_loop.txt
