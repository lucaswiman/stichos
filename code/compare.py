import tifffile,glob,cv2,numpy as np
y0,x0,N=4864,12800,6144
f=glob.glob("data/official_pred_20230702185753/*.tif")[0]
off=tifffile.imread(f,aszarr=False)[y0:y0+N,x0:x0+N]
mine=cv2.imread("outputs/pred_20230702185753_crop_y4864_x12800_6144.png",0)
cv2.imwrite("outputs/official_same_crop.png",off)
def prev(a): return cv2.resize(a,(a.shape[1]//3,a.shape[0]//3),interpolation=cv2.INTER_AREA)
cv2.imwrite("outputs/pred_crop_preview_2048.png",prev(mine))
cv2.imwrite("outputs/compare_mine_vs_official.png",np.hstack([prev(mine),prev(off)])[:, :])
a=cv2.resize(mine,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA).ravel().astype(float);b=cv2.resize(off,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA).ravel().astype(float)
print("pearson r",np.corrcoef(a,b)[0,1],"mean",mine.mean(),off.mean())
