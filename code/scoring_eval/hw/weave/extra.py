import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pickle, json; from scipy.stats import spearmanr; from wlib import *
res=pickle.load(open(f"{OUT}/q3_o3.pkl","rb")); ks=[k for k in res if "nostride" not in k]
W=np.array([res[k]["W"].mean() for k in ks]); A=np.array([res[k]["AP"].mean() for k in ks]); print("excluding nostride, n",len(ks),spearmanr(-W,A).correlation)
t=json.load(open(f"{OUT}/q1_table.json"))
for k,v in t.items(): print(f"| {k} | {v['vert_fibre_axis_deg']:.1f} ({v['vert_contrast']:.1f}x) | {v['horiz_fibre_axis_deg']:.1f} ({v['horiz_contrast']:.1f}x) | {v['peak_ridge_freq_cyc_mm']:.0f} ({v['period_um_at_peak']:.0f} um), {v['peak_ridge_ratio']:.1f}x | {v['nyquist_ridge_ratio']:.1f}x | {v['W']:.3f} |")
# E6 k1_s* scale knob W
print({k:(round(float(res[k]['W'].mean()),3),round(float(res[k]['AP'].mean()),3)) for k in res if k.startswith('E6/k1')})
# bench s1 map-level
