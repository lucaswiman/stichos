#!/bin/bash
# Render every segment listed in data/render_jobs.txt (name, mesh URL, volume level-2 URL, chunk cache) with render_segment.py.
cd /home/lucaswiman/personal/scrollprize
while read name mesh vol cache; do
  [ -f data/$name/ct96.npy ] && continue; mkdir -p data/$name
  .venv/bin/python -I code/unread/render_segment.py data/$name "$mesh" "$vol" $cache > data/$name/render.log 2>&1; echo "$name: $(grep -v Warn data/$name/render.log | tail -n 1)"
done < data/render_jobs.txt; echo "all rendered $(date +%H:%M)"
