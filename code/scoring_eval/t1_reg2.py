import numpy as np, cv2
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T1"
o=np.load(f"{O}/off_ds8.npy").astype(np.float32); p=np.load(f"{O}/p1_ds8.npy").astype(np.float32)
S0=1.0620
q=cv2.resize(p,None,fx=1/S0,fy=1/S0,interpolation=cv2.INTER_AREA); print(o.shape,q.shape)
P=384; rows=[]
for y in range(0,o.shape[0]-P,320):
    for x in range(0,o.shape[1]-P,320):
        a=o[y:y+P,x:x+P]
        if a.mean()<20 or a.std()<5: continue
        # search q in a window around; use matchTemplate with inner patch of o
        m=64; t=a[m:-m,m:-m]; y0=max(0,y-m-24);x0=max(0,x-m-24)
        w=q[y0:y+P+24,x0:x+P+24]
        if w.shape[0]<t.shape[0]+4 or w.shape[1]<t.shape[1]+4: continue
        r=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED); _,mx,_,loc=cv2.minMaxLoc(r)
        # sub-pixel parabola
        lx,ly=loc; dx=loc[0]+x0-(x+m); dy=loc[1]+y0-(y+m)
        rows.append((y+P/2,x+P/2,dy,dx,mx))
A=np.array(rows); print(len(A))
good=A[A[:,4]>0.5]; print("good",len(good)); print(np.round(good[::max(1,len(good)//25)],2))
np.save(f"{O}/reg_local.npy",A)
