#!/bin/bash
# Download and prepare further Scroll 1 regions (16.5 GB each, public bucket, anonymous). Resumable.
cd /home/lucaswiman/personal/scrollprize; P=".venv/bin/python -I"
for row in $($P -c "import json; print(' '.join(f\"{r['name']}:{r['y0']}:{r['x0']}\" for r in json.load(open('outputs/scorer_loss/more_regions.json'))))"); do
  IFS=: read n y x <<< "$row"; d=data/crop_20230702185753_$n; mkdir -p $d; f=$d/vol_y${y}_x${x}_12288.npy
  if [ ! -f outputs/scorer_loss/pilot_$n/canon.npy ]; then
    [ -f $d/done ] || { $P code/fetch_crop.py 20230702185753 $y $x 12288 12288 $f && touch $d/done; }
    $P code/scorer_loss/rn_make.py $n
  fi; echo "ready $n $(date +%H:%M)"
done
