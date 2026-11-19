import numpy as np; from sklearn.metrics import average_precision_score as aps
R="/home/lucaswiman/personal/scrollprize"
z=np.load(f"{R}/outputs/scorer_loss/pilot/s1_ds4_lab.npz"); ink,sup=z["ink"],z["sup"]; print(ink.shape,sup.mean(),ink.mean(), sup[:,:1536].mean(), sup[:,1536:].mean())
P=np.load(f"{R}/outputs/scorer_loss/A2/none/map000.npy").astype(np.float32)
for nm,sl in (("L",slice(0,1536)),("R",slice(1536,3072))):
    m=sup[:,sl]; print(nm, aps(ink[:,sl][m],P[:,sl][m]))
z2=np.load(f"{R}/outputs/scorer_loss/pilot_r2/s1_ds4_lab.npz"); print(z2.files, z2["sup"].mean())
P=np.load(f"{R}/outputs/scorer_loss/A2_r2/none/map000.npy").astype(np.float32)
m=z2["sup"]; print("r2 all", aps(z2["ink"][m],P[m]))
for nm,sl in (("L",slice(0,1536)),("R",slice(1536,3072))):
    m=z2["sup"][:,sl]; print(nm, aps(z2["ink"][:,sl][m],P[:,sl][m]))
