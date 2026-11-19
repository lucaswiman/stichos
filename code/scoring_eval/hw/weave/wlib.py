import numpy as np, cv2
R="/home/lucaswiman/personal/scrollprize"; OUT=f"{R}/outputs/scoring_eval/HW/weave"
def load_r1(name):
    if name=="ct": return np.load(f"{R}/outputs/scorer_loss/pilot/s1_ds4_16pl.npy",mmap_mode="r")
    if name=="std":
        im=cv2.imread(f"{R}/outputs/pred_20230702185753_big_y3584_x14336_12288.png",cv2.IMREAD_UNCHANGED).astype(np.float32); im=im/ (65535. if im.max()>255 else 255.)
        return cv2.resize(im,(3072,3072),interpolation=cv2.INTER_AREA)
    return np.load(f"{R}/outputs/scorer_loss/A2/{name}.npy").astype(np.float32)
def tile_spectra(img, T=512, step=None, win=True):
    """mean 2D power spectrum (fftshift) over tiles; img mean-removed per tile"""
    step=step or T; H,W=img.shape; w=np.outer(np.hanning(T),np.hanning(T)).astype(np.float32); acc=0; n=0
    for y in range(0,H-T+1,step):
        for x in range(0,W-T+1,step):
            t=img[y:y+T,x:x+T].astype(np.float32); t=(t-t.mean())*w; acc=acc+np.abs(np.fft.fftshift(np.fft.fft2(t)))**2; n+=1
    return acc/n
def radial_angle(P):
    T=P.shape[0]; f=np.fft.fftshift(np.fft.fftfreq(T)); fx,fy=np.meshgrid(f,f); return np.hypot(fx,fy), np.degrees(np.arctan2(fy,fx))%180
