# Native-resolution DINOvol transfer to Paris 4

A frozen released DINOvol PS8 encoder and an identically configured seeded random encoder received 120³ native CT cubes. A fixed L2 logistic probe fit marked pixels from PHerc0841, PHerc0814 and PHerc1667 on their exported surfaces, with equal total weight per donor scroll. Paris 4 ink classes were opened after all scores were written. The publicly released certainty mask set evaluation eligibility within a fixed lattice. Thirty-one w01 and forty w00 spatial blocks contributed an aligned window and both lateral controls. The w01 sampling extent is the previously studied Paris 4 positive-control region. The w00 winding contributes distinct registered regions. All contrasts use the same certainty and geometry masks.

The matched-resolution control box-averages each exact physical CT cube to 30³ (about 9.6 µm) and resamples to 120³ before applying the same normalization and PS8 encoder. This preserves the field of view, patch lattice and 3D query locations. Effective CT signal resolution differs. Every model fits its own readout with the same donors and parameters. The lateral controls shift 64 level-2 chart pixels left and right, about 614 µm nominal. Each control uses a disjoint CT box from its aligned pair. The primary endpoint is the zero-depth exported surface. The ±57.6 µm sensitivity runs reuse the same fitted readout. Signed depth follows the existing row-tangent × column-tangent normal convention.

Paris 4 and PHerc0814 CT were included in PS8 self-supervised training. PHerc0841 and PHerc1667 are absent from its archived data list. The release is step 352500 and was run on the RTX 4060 Ti. [PS8 release](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500) · [Archived model code](https://github.com/ScrollPrize/dinovol/tree/494c6b666318b91d0474021ddbee6562059e3a86) · [Public ink and geometry releases](https://scrollprize.org/open_problems/ink_detection)

| Donor | Native pitch (µm) | Windows | Marked pixels | Ink pixels |
|---|---:|---:|---:|---:|
| PHerc0814 | 2.399 | 9 | 1,258 | 716 |
| PHerc0841 | 2.403 | 51 | 7,282 | 1,971 |
| PHerc1667 | 2.399 | 18 | 2,573 | 1,231 |

## Exported surface

Columns list AP with 95% paired spatial-block intervals on the differences. Pooled intervals retain each winding’s block count. Left and right APs are averaged after scoring each arm.

| Winding | Pixels / blocks | Prevalence | PS8 native AP / AUROC | PS8 coarse AP | Random native AP | Random coarse AP | PS8 native − coarse | PS8 native − random native | PS8 native − lateral shifts |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| Paris4_w01 | 4,129 / 31 | 0.1843 | 0.1881 / 0.4813 | 0.2316 | 0.1802 | 0.1707 | -0.0435 [-0.1741, +0.0392] | +0.0079 [-0.1470, +0.1442] | +0.0051 [-0.0779, +0.1141] |
| Paris4_w00 | 5,631 / 40 | 0.2278 | 0.3829 / 0.6163 | 0.3670 | 0.2309 | 0.2186 | +0.0160 [-0.1395, +0.1686] | +0.1520 [-0.0221, +0.3915] | +0.1342 [-0.0033, +0.3193] |
| pooled | 9,760 / 71 | 0.2094 | 0.2708 / 0.5664 | 0.2865 | 0.2079 | 0.1965 | -0.0157 [-0.1161, +0.0760] | +0.0629 [-0.0362, +0.1990] | +0.0582 [-0.0112, +0.1710] |

## Signed-depth sensitivity

| Winding | Depth (µm) | PS8 native AP | PS8 coarse AP | Random native AP | Native left / right AP | Native − mean lateral [95%] |
|---|---:|---:|---:|---:|---:|---|
| Paris4_w01 | -57.6 | 0.1509 | 0.1547 | 0.1424 | 0.2461 / 0.2764 | -0.1104 [-0.2909, -0.0118] |
| Paris4_w01 | +0.0 | 0.1881 | 0.2316 | 0.1802 | 0.2009 / 0.1651 | +0.0051 [-0.0779, +0.1141] |
| Paris4_w01 | +57.6 | 0.1577 | 0.2245 | 0.1463 | 0.2391 / 0.2602 | -0.0919 [-0.3147, +0.0475] |
| Paris4_w00 | -57.6 | 0.2808 | 0.2876 | 0.2308 | 0.3071 / 0.2567 | -0.0011 [-0.1856, +0.2179] |
| Paris4_w00 | +0.0 | 0.3829 | 0.3670 | 0.2309 | 0.2984 / 0.1992 | +0.1342 [-0.0033, +0.3193] |
| Paris4_w00 | +57.6 | 0.2147 | 0.3000 | 0.2252 | 0.2225 / 0.1739 | +0.0165 [-0.0402, +0.1053] |
| pooled | -57.6 | 0.2180 | 0.2245 | 0.1854 | 0.2729 / 0.2647 | -0.0508 [-0.1648, +0.0767] |
| pooled | +0.0 | 0.2708 | 0.2865 | 0.2079 | 0.2480 / 0.1772 | +0.0582 [-0.0112, +0.1710] |
| pooled | +57.6 | 0.1858 | 0.2644 | 0.1878 | 0.2268 / 0.1979 | -0.0266 [-0.0993, +0.0399] |

Actual paired CT-cube center distances spanned 585–628 µm (median 610 µm) across the two displaced sources. The random control has one fixed seed. This is a single target scroll with two sampled windings.

[Region and registration plan](plan.json) · [Masked metrics and block resamples](results.json) · [Inference provenance](inference.json)
