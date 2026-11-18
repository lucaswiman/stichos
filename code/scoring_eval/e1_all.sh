cd /home/lucaswiman/personal/scrollprize; O=outputs/scoring_eval/E1
for b in 0 5.12 9.6; do E1_BLUR=$b .venv/bin/python -I code/scoring_eval/e1_run.py $O/e1_eq_b$b.pkl 2 60 > $O/eq_b$b.log 2>&1; done
