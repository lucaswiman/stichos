"""Measure warmed CT pretraining throughput and framework-managed GPU memory."""
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from train_surface import OUT,load_data,pretrain


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    start=time.monotonic()
    manifest,data=load_data()
    torch.cuda.synchronize()
    loaded=time.monotonic()-start
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        pretrain("centre",3101,25,data,Path(tmp))
        torch.cuda.reset_peak_memory_stats()
        _,seconds=pretrain("centre",3102,200,data,Path(tmp))
    out=dict(device=torch.cuda.get_device_name(),cache_to_gpu_seconds=loaded,
             patch_batch=16,steps=200,seconds=seconds,presentations_per_second=3200/seconds,
             peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
             peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
             unique_ssl=len(manifest["ssl"]),torch=torch.__version__)
    (OUT/"surface_5000_400/calibration.json").write_text(json.dumps(out,indent=2))

if __name__=="__main__":
    main()
