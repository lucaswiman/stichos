import numpy as np, cv2
R="/home/lucaswiman/personal/scrollprize"; O=f"{R}/outputs/scoring_eval/T1"
o=np.load(f"{O}/off_ds8.npy").astype(np.float32); p=np.load(f"{O}/p1_ds8.npy").astype(np.float32)
print(o.shape,p.shape, o.mean(), p.mean())
def best(s):
    q=cv2.resize(p,None,fx=1/s,fy=1/s,interpolation=cv2.INTER_AREA)
    h=min(o.shape[0],q.shape[0]);w=min(o.shape[1],q.shape[1])
    a=o[:h,:w];b=q[:h,:w]
    # phase correlation w/ window
    win=cv2.createHanningWindow((w,h),cv2.CV_32F)
    (dx,dy),r=cv2.phaseCorrelate(a-a.mean(),b-b.mean(),win)
    return dx,dy,r
for s in (1.058,1.060,1.0615,1.0621,1.063,1.065,1.0):
    print(s,best(s))
