#!/bin/bash
# planted-handwriting refiners. usage: WAITPID=<pid> planted.sh   (waits for another job to finish first)
cd /home/lucaswiman/personal/scrollprize; O=outputs/scorer_loss/planted; mkdir -p $O
[ -n "$WAITPID" ] && while kill -0 $WAITPID 2>/dev/null; do sleep 20; done
run() { f=$O/planted_$1_${2//,/-}_$3_s0.json; [ -f $f ] || .venv/bin/python -I code/scorer_loss/planted.py $1 $2 $3 1500 0 > $O/log_$1_${2//,/-}_$3.txt 2>&1; echo "done $1 $2 $3 $(date +%H:%M)"; grep "^r" $O/log_$1_${2//,/-}_$3.txt | cut -c1-260; }
run letter r1,r2 others & run random r1,r2 others & run letter r1,r2 self & wait
run letter r4,r7 others & run cleaner r1,r2 others & run letter r1,r2 all & wait
