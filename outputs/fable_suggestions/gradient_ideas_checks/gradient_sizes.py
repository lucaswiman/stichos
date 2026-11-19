"""Size of the gradient before clipping (as logged in train.json) for ink-loss arms and handwriting-gradient arms, regions 1, 2, 7."""
import json, os, numpy as np
S = '/home/lucaswiman/personal/scrollprize/outputs/scorer_loss'
for reg, A in (('r1', 'A2'), ('r2', 'A2_r2'), ('r7', 'A2_r7')):
    print(reg)
    for arm in ['oracle_s0', 'oracle_s0_n10', 'oracle_s0_loop1_foldA', 'pl_s0', 'ls_s0_online_foldA', 'spec_s0_anchonly_foldA', 'i5_s0', 'i5_s0_cons', 'pl_s0_i5w', 'ls_s0_grad_foldA', 'ls_s0_all_foldA', 'ls_s0_fdivlab_foldA', 'ls_s0_gradanch_foldA']:
        f = f'{S}/{A}/{arm}/train.json'
        if not os.path.exists(f): continue
        d = json.load(open(f)); g = np.array([l['gnorm'] for l in d['log']]); al = d.get('anch_log')
        print(f'  {arm:28s} median {np.median(g):7.2f}   10-90% {np.quantile(g, .1):6.2f} to {np.quantile(g, .9):7.2f}', ('| target %.1f anchor %.2f cosine %+.2f' % (np.median([x['g_target'] for x in al]), np.median([x['g_anchor'] for x in al]), np.mean([x['cos'] for x in al]))) if al else '')
