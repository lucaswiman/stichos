"""Download zarr chunks near the mesh patch (rows 9728:13824, cols 15360:19456 of the flattened segment) for Stage 2.
usage: fetch_s2.py {ct|ink3d} outdir   (raw v2 chunk files saved at <outdir>/<level>/z/y/x plus .zarray)"""
import sys,os,numpy as np,tifffile,requests
from concurrent.futures import ThreadPoolExecutor
kind,out=sys.argv[1],sys.argv[2]
B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/"
if kind=="ct": base=B+"volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0/"; lvl=0; C=128; reach=417+128; shp=(75784,32693,32693)
else: base=B+"representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/2/"; lvl=2; C=256; reach=1250+256; shp=(18946,8174,8174)  # +-3mm
M="/home/lucaswiman/personal/scrollprize/data/s2_mesh/"
x,y,z=[tifffile.imread(M+f"{c}.tif") for c in "xyz"]
r0,r1,c0,c1=9728//20,13824//20,15360//20,19456//20
P=np.stack([x,y,z],-1)[r0:r1+1:2,c0:c1+1:2].reshape(-1,3).astype(np.float64)
Pf=np.stack([x,y,z],-1).astype(np.float64)
# normals from finite differences on the full-res mesh
dr=np.gradient(Pf,axis=0); dc=np.gradient(Pf,axis=1); n=np.cross(dr,dc); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9
N=n[r0:r1+1:2,c0:c1+1:2].reshape(-1,3)
f=1.0/(2**lvl)
keys=set()
for t in np.arange(-reach,reach+1,C/2.0):
    q=(P+t*N)*f   # x,y,z in level voxels
    ci=np.floor(q[:,::-1]/C).astype(int)   # (z,y,x) chunk idx
    ok=(ci>=0).all(1)&(ci[:,0]<shp[0]//C+1)&(ci[:,1]<shp[1]//C+1)&(ci[:,2]<shp[2]//C+1)
    keys.update(map(tuple,ci[ok]))
keys=sorted(keys); print(kind,"chunks",len(keys),flush=True)
os.makedirs(out,exist_ok=True)
s=requests.Session(); s.mount("https://",requests.adapters.HTTPAdapter(pool_maxsize=64))
open(out+"/.zarray","wb").write(s.get(base+".zarray").content)
done=[0,0]
def get(k):
    p=out+"/"+"/".join(map(str,k))
    if os.path.exists(p): return
    for _ in range(5):
        try: r=s.get(base+"/".join(map(str,k)),timeout=60)
        except Exception: continue
        if r.status_code==200:
            os.makedirs(os.path.dirname(p),exist_ok=True); open(p+".tmp","wb").write(r.content); os.rename(p+".tmp",p); done[1]+=len(r.content); break
        if r.status_code==404: break
    done[0]+=1
    if done[0]%500==0: print(done[0],len(keys),done[1]/1e9,"GB",flush=True)
with ThreadPoolExecutor(32) as ex: list(ex.map(get,keys))
print("done",done)
