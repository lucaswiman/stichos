"""Unit-level analysis of an LLM run: decision vs human majority inside the unit."""
import sys, json, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT

for run in sys.argv[1:]:
    recs = [json.loads(l) for l in (OUT / 'runs' / run / 'decisions.jsonl').read_text().splitlines()]
    tab = collections.Counter(); px = collections.Counter()
    for r in recs:
        n = r['c_ink'] + r['c_bg']
        if n < 50:
            truth = 'unlabeled'
        else:
            f = r['c_ink'] / n
            truth = 'ink' if f >= .7 else 'bg' if f <= .3 else 'mixed'
        tab[(r['decision'], truth)] += 1
        px[(r['decision'], 'ink_px')] += r['c_ink']; px[(r['decision'], 'bg_px')] += r['c_bg']
    print('==', run, len(recs))
    truths = ['ink', 'mixed', 'bg', 'unlabeled']
    print('decision'.ljust(12) + ''.join(t.rjust(10) for t in truths) + '   human ink px / bg px inside')
    for d in ['ink', 'background', 'unsure', 'missing']:
        if any(tab[(d, t)] for t in truths):
            print(d.ljust(12) + ''.join(str(tab[(d, t)]).rjust(10) for t in truths) + f"   {px[(d, 'ink_px')]:>9} / {px[(d, 'bg_px')]:<9}")
