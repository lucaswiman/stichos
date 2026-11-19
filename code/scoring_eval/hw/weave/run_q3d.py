import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, bench; from weave_index import *
for band,hw in (((4.0,9.5),5.0),((3.0,9.5),5.0)):
    sc={}
    for g in ("s1","o3"):
        P=bench.B(g)["P"].astype(np.float32); n,f=P.shape[:2]; S=np.zeros((n,f))
        for i in range(n):
            for j in range(f): S[i,j]=-weave_index(P[i,j],52.5,T=192,band=band,hw=hw)
        sc[g]=S
    print("band",band); bench.report(f"weave index (negated), 52.5um, T=192, band {band[0]}-{band[1]} cyc/mm",sc)
    # also tile-pooled W: map-level (energy pooled) is mean of frame W here
