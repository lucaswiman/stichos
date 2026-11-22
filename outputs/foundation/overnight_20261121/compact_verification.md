# mcr worker verification

Staged on `mcr.local` under `~/personal/scrollprize-transformer`. The local and deployed worker SHA-256 both equal `8ae1a3ffa6ad184600661107c360a517e06860d76950ae3d0bf3b631fe345b5d`. The remote environment imports Python 3.10.12, PyTorch 2.6.0+cu124, NumPy 2.2.6, and scikit-learn 1.7.2. The GPU is an RTX 4060 Ti with 8 GB VRAM. About 604 GiB was available on the output filesystem at staging.

| Bounded pilot job | Actual fit | Training seconds (adaptation only) | Verified output |
|---|---:|---:|---|
| 1, pretrained boundary | 2,400 adaptation updates | 10.261 | Both held-out donors and targets, fenced score and checkpoint files, atomic result |
| 18, expanded pretrained BCE | 160 SSL + 160 adaptation updates | 0.721 | Trained from 32 eligible non-target groups plus registered slots, scored held-out reconstruction, wrote a shared start |
| 19, expanded pretrained boundary | 160 adaptation updates | 0.920 | Reused job 18's frozen outpainting start and recorded reference job 18 |
| 30, multiresolution BCE | 128 adaptation updates | 1.003 | Native and pooled CT readout, both targets, atomic result |

The smoke files are in the remote temporary data tree and are separate from the production run. Timing excludes initial setup and final score output. Larger readers and trainable encoder suffixes may run more slowly. These brief smoke metrics are execution checks.
