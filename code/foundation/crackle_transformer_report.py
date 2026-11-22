"""Write the experiment report from the verified checkpoints and scored groups."""
import json

from crackle_transformer_ssl import RUN


def read(name):
    return json.loads((RUN/name).read_text())


def pct(v):
    return f"{100*v:.1f}"


def main():
    pairs=read("pairs.json"); dense=read("systematic.json"); textures=read("texture_baseline.json")
    def rate(v):
        lo,hi=v["interval"]
        return f"{pct(v['mean'])}% [{pct(lo)}, {pct(hi)}]"
    rows=["# A 1 mm transformer for ink texture","",
          "The 1 mm transformer favored ink over grooved bare papyrus in 55.2% of the held-out Paris 4 comparisons and 34.7% of the independent Fragment 3 comparisons. The Paris 4 difference from the 0.23 mm transformer was +1.9 percentage points, with a paired 95% interval of −8.1 to +12.1. On the historical Y/K sites, enlarging the field lowered the observed rate from 60.5% to 38.6%. These results give little support for using this checkpoint to score model-generated ink or supply optimization gradients.","",
          "## Matched ink and bare centers","",
          "The table gives equal weight to spatial regions on Paris 4 and spatial blocks on Fragment 3. A win requires a higher probability at the ink center. Chance is 50%. Brackets give 95% intervals from 4,000 paired group resamples, conditional on the tested specimens. The prediction is the mean of three separately trained and donor-calibrated seeds.","",
          "| Test sites and negative control | Pairs | 1 mm transformer | 0.23 mm transformer | 1 mm without Paris pretraining | 1 mm random encoder initialization |",
          "|---|---:|---:|---:|---:|---:|"]
    for title,ep,c in (("Paris 4, ordinary bare","paris","ordinary"),("Paris 4, grooved bare","paris","grooved"),
                       ("Fragment 3, ordinary bare","fragment","ordinary"),("Fragment 3, grooved bare","fragment","grooved"),
                       ("Handmer Y/K, grooved bare","yk","grooved"),("Visually reviewed 1 mm clefts","clefts","grooved")):
        a=pairs[ep][c]
        rows.append(f"| {title} | {a['wide_raw']['pairs']} | {rate(a['wide_raw'])} | {pct(a['narrow_raw']['mean'])}% | {pct(a['no_paris_raw']['mean'])}% | {pct(a['random_raw']['mean'])}% |")
    rows += ["","The Paris 4 primary endpoint contains 409 pairs in eight regions. Per-pair counting gave 239 wins. Region weighting gives each region the same influence regardless of the number of qualifying sites. The historical control contains 38 overlapping pairs in five blocks selected from the original 0.25 mm Y/K analysis. Its smaller bare controls guarantee bare centers, and the 1 mm model can also see surrounding tissue. Across the remainder of the fragment-wide analysis the 1 mm test uses the previously defined 150 pairs, including the 12 reviewed clefts.","",
             "On the 1 mm Paris 4 grooved endpoint, shuffling lateral positions while preserving the depth profile at each pixel gave 51.8%. Keeping only the same translated ink-interior stencil on both sides gave 54.2%. The primary intact advantage over shuffled inputs was +3.4 points [−5.2, +12.1]. For the stencil control, excluded pixels were filled with the mean of the retained pixels at the same depth. These are inference-time perturbations of a reader trained on unmasked CT.","",
             "## What happens to the earlier texture reader on full CT crops?","",
             "I reran the earlier hand-designed texture comparison after observing the transformer results. The interior-trained coefficients came from the original 176 Fragment 1 training pairs. At deployment, the full-crop version computes dark-valley and directional-variation summaries over all eligible pixel positions in a 103 × 103 field, so a crop receives the same score in isolation. The published marked-interior reference used subsampled descriptor positions. Both training and inference inputs change in the last column.","",
             "| Grooved bare endpoint | Marked interiors at training and test | Marked interiors at training, full CT at test | Full CT at training and test |","|---|---:|---:|---:|"]
    for ep in ("Paris4","Fragment3"):
        v=textures[ep]["grooved"]
        rows.append(f"| {ep} | {rate(v['marked_train_marked_test'])} | {rate(v['marked_train_full_test'])} | {rate(v['full_train_full_test'])} |")
    rows+=["","The interior-based comparison supplies an ink stencil during evaluation. The latter two columns use only CT at inference. These texture scores rank sites and have no probability calibration. [Texture coefficients](texture_ranker.json) · [Full-field feature implementation](../../../code/foundation/crackle_transformer_baseline.py)","",
           "## Systematically sampled pixels and probability maps","",
           "A second evaluation used an 80-pixel lattice independent of the matched centers. At each eligible site it scored every marked pixel in the central 8 × 8 core. The displacement control predicted from a crop 128 working pixels to the right, approximately 1.23 mm. Both CT footprints needed at least 98% nonzero material at the central plane. These are pooled metrics on one specimen per row.","",
           "| Held-out specimen | Cores | Marked pixels | Ink fraction | Average predicted probability | Aligned AP | Displaced AP | Aligned AUROC |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ep in ("Paris4","Fragment3"):
        v=dense[ep];a=v["aligned"]
        rows.append(f"| {ep} | {v['cores']} | {a['n']:,} | {a['prevalence']:.3f} | {a['mean_probability']:.3f} | {a['ap']:.3f} | {v['displaced']['ap']:.3f} | {a['auc']:.3f} |")
    rows+=["","The held-out donor sample used to calibrate the head had 47.8% marked ink. All three calibration slopes were small, and two reached the prespecified lower bound of 0.02. In the mapped examples the ensemble probabilities occupied 0.470–0.493. The maps include a second rendering with an expanded color scale to show that small variation. On Paris 4, black denotes marked ink, white marked bare papyrus and gray unmarked. The Paris display window was chosen by labeled coverage alone. The fragment display covers the previously registered Y/K close-up.","",
           "![CT, optical or marked reference, and two views of the calibrated ink probabilities](examples.png)","","## Training and controls","",
           "- The primary backbone was a six-block 3D vision transformer with 192 features, six attention heads and 8 × 8 × 8 voxel tokens. It learned to predict surrounding CT from a visible rectangular region. Each of three initializations received 1,600 updates with eight crops per update from seven uniformly sampled scrolls. Six sources contributed 1,152 registered surface slabs in total. Paris 4 contributed 192 unlabeled slabs from region r7 on winding 20230702185753. Every seed sampled all 192. The minimum in-plane gap between the Paris pretraining footprints and the primary matched test footprints was 3.98 mm.",
           "- Only PHerc0814, PHerc0009B and exposed Fragment 1 supplied adaptation and calibration labels. Training used 2,345 crops, including ordinary and groove-enriched bare sites from Fragment 1. A separate 504 crops from held-out donor segments or fragment blocks supplied calibration. Donor-specific crop resampling aligned lateral working pitches near 9.6 µm. The fragments used 16 measured depth planes, native indices 8 through 53 in steps of three, with 3 × 3 lateral averaging to 9.72 µm. Paris 4 used its 16-channel 9.6 µm render with source depth averaging. Neither endpoint supplied ink labels during model fitting or calibration.",
           "- Each 104 × 104 × 16 input covers about 1.0 mm × 1.0 mm along the sheet. The narrow arm used its central 24 × 24 pixels, about 0.23 mm. Both predict the central 8 × 8 pixels. Each arm received the same 800 supervised updates and balanced donor/class draws. The patch embedding and first five blocks stayed frozen. The final block, encoder output normalization and ink head contained 489,184 of 2,812,000 parameters. The frozen tensors of all three primary checkpoints matched their pretrained values exactly. The saved readout uses the two central tokens as queries in the final attention block and was verified against the full-block output.",
           "- The six-scroll control used the existing six-source outpainting checkpoints at the same update budget. The random control trained the same final layers above a frozen random prefix. The Paris and Fragment 3 controls share the same target centers across arms. The center ranking uses the mean calibrated probability of the central 3 × 3 pixels. The held-out Paris labels are published annotations. Only the detached fragment has an independent optical reference. Because the full CT crop includes both sides of potential stroke boundaries, its score alone cannot establish which material feature the network used.","",
           "## Reproduction and artifacts","",
           "From the project root, use the project virtual environment and the existing donor and Paris 4 caches. The data builder retrieves any missing public fragment layers. The saved primary checkpoints and donor calibration files are under the wide directory.","",
           "```sh",".venv/bin/python code/foundation/crackle_transformer_ssl.py",".venv/bin/python code/foundation/crackle_transformer_data.py train",".venv/bin/python code/foundation/crackle_transformer_data.py eval","OPENBLAS_NUM_THREADS=1 .venv/bin/python code/foundation/crackle_transformer.py","OPENBLAS_NUM_THREADS=1 .venv/bin/python code/foundation/crackle_transformer_evaluate.py","OPENBLAS_NUM_THREADS=1 .venv/bin/python code/foundation/crackle_transformer_baseline.py",".venv/bin/python code/foundation/crackle_transformer_report.py","```","",
           "[Paired results and per-seed scores](pairs.json) · [Systematic evaluation](systematic.json) · [Texture controls](texture_baseline.json) · [Primary checkpoint, seed 0](wide/seed0.pt) · [Model and inference code](../../../code/foundation/crackle_transformer.py) · [Earlier physical-scale experiment](../crackle/report.md)",""]
    (RUN/"report.md").write_text("\n".join(rows))


if __name__=="__main__":
    main()
