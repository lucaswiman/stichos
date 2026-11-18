"""plan -> download -> render -> infer -> remap for regions in regions.json.
python run_regions.py STAGE [--only SUBSTR ...]"""
import argparse, json, time, sys
import numpy as np
import hrlib

LOG = hrlib.OUT / 'run_regions.log'


def log(*a):
    s = ' '.join(map(str, a)); print(s, flush=True)
    with LOG.open('a') as f:
        f.write(time.strftime('%H:%M:%S ') + s + '\n')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['plan', 'download', 'process', 'all'])
    ap.add_argument('--only', nargs='*'); ap.add_argument('--regions', default='regions.json'); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    regions = json.loads((hrlib.OUT / a.regions).read_text())
    if a.only:
        regions = [r for r in regions if any(s in r['name'] for s in a.only)]
    contracts = {}

    def C(ds):
        if ds not in contracts:
            contracts[ds] = hrlib.Contract(ds)
        return contracts[ds]
    if a.stage in ('plan', 'download', 'all'):
        for r in regions:
            d = hrlib.region_dir(r['name']); kp = d / 'chunk-keys.json'
            if kp.exists() and not a.force:
                continue
            t = time.time(); keys = sorted(hrlib.plan_region(C(r['dataset']), r['box']))
            kp.write_text(json.dumps(dict(scan=C(r['dataset']).scan, url=C(r['dataset']).url, keys=keys)))
            log('plan', r['name'], len(keys), 'chunks', f'{time.time() - t:.0f}s')
        tot = {}
        for r in regions:
            k = json.loads((hrlib.region_dir(r['name']) / 'chunk-keys.json').read_text())
            tot.setdefault((k['scan'], k['url']), set()).update(map(tuple, k['keys']))
        log('unique chunks per scan', {s: len(v) for (s, _), v in tot.items()}, 'GB upper bound', sum(len(v) for v in tot.values()) * 2 / 1024)
    if a.stage in ('download', 'all'):
        for (scan, url), keys in tot.items():
            t = time.time(); b, n, n404 = hrlib.download(scan, url, keys, log=log)
            log('downloaded', scan, n, 'chunks', f'{b / 1e9:.2f}GB', '404', n404, f'{time.time() - t:.0f}s')
    if a.stage in ('process', 'all'):
        for r in regions:
            d = hrlib.region_dir(r['name']); c = C(r['dataset'])
            if (d / 'lr-teacher.npy').exists() and not a.force:
                continue
            t = time.time(); hrlib.render_region(c, r['box'], d); t1 = time.time()
            n, ti = hrlib.infer_region(c, d); t2 = time.time()
            hrlib.remap_region(c, r['box'], d)
            (d / 'hr-slab.npy').unlink()
            (d / 'region.json').write_text(json.dumps(dict(r, canonical_sign=c.canonical_sign, ratio=c.ratio, lr_pitch=c.lr, hr_pitch=c.hp,
                                                           origin_um=list(c.origin_um), render_s=t1 - t, infer_s=t2 - t1, tiles=n), indent=1))
            log('processed', r['name'], f'render {t1 - t:.0f}s infer {t2 - t1:.0f}s tiles {n}')


if __name__ == '__main__':
    main()
