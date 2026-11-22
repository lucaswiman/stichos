"""Compare the surface pyramid with the earlier native-derived CT on known Paris 4 tiles."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from crackle_transformer_evaluate import origins
from extended_texture_sites import ct_tile, RUN, ROOT, SIDE
from train_cubes import write_json


def main():
    segment="20230702185753"
    records=json.loads((ROOT/"data/crackle/transformer/test.json").read_text())
    start=origins()
    rows=[]
    with ThreadPoolExecutor(16) as pool:
        for name in sorted({v["name"] for v in records if v["name"].startswith("pilot")}):
            pair=next(v for v in records if v["name"]==name)
            base=np.array(start[name])//4
            assert np.all(np.array(start[name])%4==0)
            old=np.load(ROOT/"outputs/scorer_loss"/name/"s1_ds4_16pl.npy",mmap_mode="r")
            first = (base+127)//128*128
            last = (base+np.array(old.shape[:2])-SIDE)//128*128
            aligned = (base+np.array(pair["yx"][0])-SIDE//2)//128*128
            y,x=np.clip(aligned,first,last)-base
            native=old[y:y+SIDE,x:x+SIDE,7].astype("float32")
            fetched=ct_tile(segment,base+[y,x],pool).astype("float32")
            core=np.s_[12:-12,12:-12]
            a=native[core]
            good=(a>0)&(fetched[core]>0)
            def corr(b):return float(np.corrcoef(a[good],b[core][good])[0,1])
            rows.append(dict(region=name,origin=(base+[y,x]).tolist(),pixels=int(good.sum()),
                             correlation=corr(fetched),mean_absolute_error=float(np.abs(a-fetched[core])[good].mean()),
                             shifted8=[corr(np.roll(fetched,d,axis=k)) for k in (0,1) for d in (-8,8)]))
    write_json(RUN/"registration.json",rows)
    print([(r["region"],round(r["correlation"],3)) for r in rows],flush=True)


if __name__=="__main__":
    main()

