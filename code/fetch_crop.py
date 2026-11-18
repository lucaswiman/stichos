import sys,numpy as np,requests,json
from concurrent.futures import ThreadPoolExecutor
seg,y0,x0,H,W,out=sys.argv[1],*map(int,sys.argv[2:6]),sys.argv[6]
B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/%s/surface-volumes/2.4um-0.22m-78keV-volume-20260411134726.zarr/0/"%seg
z=json.loads(requests.get(B+".zarray").text); Z,Y,X=z["shape"]; C=128
assert y0%C==0 and x0%C==0 and H%C==0 and W%C==0
vol=np.lib.format.open_memmap(out,mode="w+",dtype=np.uint8,shape=(Z,H,W))
s=requests.Session(); s.mount("https://",requests.adapters.HTTPAdapter(pool_maxsize=64))
def get(a):
    cy,cx=a
    for _ in range(5):
        r=s.get(B+f"0/{y0//C+cy}/{x0//C+cx}")
        if r.status_code==200:
            vol[:,cy*C:(cy+1)*C,cx*C:(cx+1)*C]=np.frombuffer(r.content,np.uint8).reshape(Z,C,C); return
        if r.status_code==404: return
    raise RuntimeError(a)
with ThreadPoolExecutor(48) as ex: list(ex.map(get,[(a,b) for a in range(H//C) for b in range(W//C)]))
vol.flush(); print("done",vol.shape)
