cd /home/lucaswiman/personal/scrollprize
E=outputs/scoring_eval/E4
while true; do
  if [ -f $E/maps/base256.png ] && [ -f $E/maps/k3b_mirror.png ] && [ -f $E/maps/k3c_rot90.png ] && [ ! -f $E/maps/k7_tta.png ]; then
    .venv/bin/python -I -c "
import cv2,numpy as np
E='$E/maps/'; m=[cv2.imread(E+n+'.png',0).astype(np.float32) for n in ('base256','k3b_mirror','k3c_rot90')]
cv2.imwrite(E+'k7_tta.png',np.round(sum(m)/3).astype(np.uint8))"
  fi
  sleep 20   # let files finish writing
  .venv/bin/python -I code/scoring_eval/e4_truth.py >> $E/log/truth.log 2>&1
  .venv/bin/python -I code/scoring_eval/e4_score.py >> $E/log/score.log 2>&1
  [ -f $E/log/done ] && { .venv/bin/python -I code/scoring_eval/e4_truth.py >> $E/log/truth.log 2>&1; .venv/bin/python -I code/scoring_eval/e4_score.py >> $E/log/score.log 2>&1; echo POSTDONE > $E/log/postdone; break; }
  sleep 60
done
