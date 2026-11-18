cd /home/lucaswiman/personal/scrollprize
while [ ! -f outputs/scoring_eval/E4/log/done ]; do sleep 20; done
.venv/bin/python -I code/scoring_eval/e5_driver.py > outputs/scoring_eval/E5_driver.log 2>&1
