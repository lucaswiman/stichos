import tifffile,glob,cv2,numpy as np
y0,x0,N=3584,14336,12288
f=glob.glob('data/official_pred_20230702185753/*.tif')[0]
off=tifffile.imread(f)[y0:y0+N,x0:x0+N]
mine=cv2.imread("outputs/pred_20230702185753_big_y3584_x14336_12288.png",0)
p=lambda a,s: cv2.resize(a,(a.shape[1]//s,a.shape[0]//s),interpolation=cv2.INTER_AREA)
cv2.imwrite("outputs/pred_big_preview_3072.png",p(mine,4))
cv2.imwrite("outputs/official_same_crop_big_preview_3072.png",p(off,4))
cv2.imwrite("outputs/compare_big_mine_vs_official_ds8.png",np.hstack([p(mine,8),p(off,8)]))
a=p(mine,8).ravel().astype(float);b=p(off,8).ravel().astype(float)
print("pearson r",np.corrcoef(a,b)[0,1],"mean abs diff",np.abs(a-b).mean())
