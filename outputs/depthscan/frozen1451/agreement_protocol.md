# Frozen detector map checks

For each of the 54 maps in the PHerc. 1451 manifest, verify its shape, uint8 encoding and zero response outside its geometry mask. Report the mean response and the share of valid pixels above 0.5.

The Tequila and Ink9um runs reuse the exact 16 physical planes of the corresponding cached Argus window. The 17th input repeats the last plane in the presented order, as in the local Argus and Ink9um runners. The pipeline uses percentile clipping from the 1st to the 99th percentile followed by per-tile median/MAD normalization, 128-pixel tiles, 64-pixel stride and Hann blending. Cached Argus uses 256-pixel tiles with 128-pixel stride. The comparison therefore covers the local inference recipes for the three checkpoints.

For each matched surface, depth and order, compare the three detector pairs in the same nonoverlapping 1024 and 1536 pixel frames as the rearrangement test. Average each 4-by-4 pixel block, then form a band-pass from the difference between mask-normalized Gaussian filters with original-grid sigmas of 4 and 40 pixels. Report Pearson correlations across registration, four 128-pixel shifts, and the second detector in the opposite input order. All six correlations use the same mask of blocks that are fully valid at the original site and all four shifted sites. Keep shifts within the frame and average correlations equally across frames. Report frame results as well as surface summaries.

Run the same check on the known-writing PHerc0841 w00 maps at the published surface. Compare the reduced fine-scan Argus maps with native-scan Tequila and Ink9um. The archive only has the native-scan maps in their normal order, so the fully reversed comparison applies only to PHerc. 1451. Tequila and Ink9um also have a same-acquisition control. The published PHerc0841 maps use their existing tiling recipes.

Report registration as descriptive evidence. The PHerc. 1451 detectors share the same CT and geometry. Tequila and Ink9um also share their network architecture and four-scroll training sources. Tissue texture and the inference tile grid can both contribute to registration.
