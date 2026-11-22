# Frozen transformer transfer to an exposed fragment

The PHerc. Paris 2 Fr 47 optical benchmark uses 49 fixed aligned patch pairs, 19 spatial blocks and 193,455 jointly material-masked model-grid pixels. Ink prevalence is 0.197. Infrared darkness scored AP 0.792 at the registered coordinates and 0.294 after a 1.24 mm lateral displacement. This registration check uses the photograph from which the ink labels were drawn.

Each arm uses three fixed seeds. We evaluated 16 observed CT planes in the prelocked public file order, then reversed the input planes in a separate sensitivity check. The depth sign relative to the rolled-scroll donor meshes is unverified. CT and the infrared ink reference come from distinct sensing modalities.

## Low donor budget

| Token shape | Arm | Seed 0 AP | Seed 1 AP | Seed 2 AP | Aligned AP | AUROC | Shifted AP | Aligned − shifted [95%] | Aligned − own scratch [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 8×8×8 | scratch | 0.2182 | 0.2320 | 0.2119 | 0.2207 | 0.5553 | 0.1842 | +0.0365 [+0.0022, +0.0700] | — |
| 8×8×8 | outpaint | 0.2121 | 0.2665 | 0.3070 | 0.2619 | 0.5734 | 0.1897 | +0.0722 [+0.0068, +0.1523] | +0.0412 [-0.0098, +0.1115] |
| 4×8×8 | scratch | 0.2521 | 0.2613 | 0.2267 | 0.2467 | 0.5914 | 0.2085 | +0.0382 [-0.0235, +0.0901] | — |
| 4×8×8 | outpaint | 0.1668 | 0.1560 | 0.1784 | 0.1671 | 0.4467 | 0.1733 | -0.0062 [-0.0355, +0.0194] | -0.0796 [-0.1300, -0.0286] |

At equal supervised update count, thin-minus-cubic outpaint AP was -0.0948 [-0.1899, -0.0147].

## Full donor budget

| Token shape | Arm | Seed 0 AP | Seed 1 AP | Seed 2 AP | Aligned AP | AUROC | Shifted AP | Aligned − shifted [95%] | Aligned − own scratch [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 8×8×8 | scratch | 0.1991 | 0.1948 | 0.1860 | 0.1933 | 0.4885 | 0.1925 | +0.0008 [-0.0276, +0.0224] | — |
| 8×8×8 | cube | 0.1978 | 0.1800 | 0.1796 | 0.1858 | 0.4798 | 0.1893 | -0.0035 [-0.0339, +0.0141] | -0.0075 [-0.0182, +0.0074] |
| 8×8×8 | outpaint | 0.2060 | 0.1873 | 0.1945 | 0.1959 | 0.4930 | 0.1954 | +0.0005 [-0.0353, +0.0247] | +0.0026 [-0.0027, +0.0094] |
| 8×8×8 | matched | 0.1995 | 0.1980 | 0.1864 | 0.1946 | 0.5060 | 0.1999 | -0.0053 [-0.0598, +0.0288] | +0.0013 [-0.0343, +0.0694] |
| 4×8×8 | scratch | 0.1921 | 0.1877 | 0.1793 | 0.1864 | 0.4688 | 0.1987 | -0.0123 [-0.0500, +0.0141] | — |
| 4×8×8 | outpaint | 0.1929 | 0.1882 | 0.1849 | 0.1887 | 0.4700 | 0.1985 | -0.0098 [-0.0553, +0.0212] | +0.0023 [-0.0058, +0.0131] |
| 4×8×8 | matched | 0.2150 | 0.2192 | 0.1859 | 0.2067 | 0.4901 | 0.2026 | +0.0041 [-0.0419, +0.0398] | +0.0203 [+0.0072, +0.0355] |

At equal supervised update count, thin-minus-cubic outpaint AP was -0.0072 [-0.0265, +0.0102].

## Reversed-order sensitivity

The primary evaluation retains the prelocked public plane order. The reversed-order comparison below uses the same paired spatial blocks and lateral displacement.

| Donor budget | Token shape | Arm | Reversed aligned AP | Reversed displaced AP | Difference [95%] |
|---|---|---|---:|---:|---|
| low | 8×8×8 | scratch | 0.2333 | 0.2156 | +0.0177 [-0.0219, +0.0589] |
| low | 8×8×8 | outpaint | 0.2398 | 0.2411 | -0.0012 [-0.0806, +0.0744] |
| low | 4×8×8 | scratch | 0.2179 | 0.2091 | +0.0088 [-0.0355, +0.0573] |
| low | 4×8×8 | outpaint | 0.2717 | 0.2038 | +0.0679 [-0.0567, +0.1953] |
| full | 8×8×8 | scratch | 0.2301 | 0.1924 | +0.0377 [+0.0036, +0.0785] |
| full | 8×8×8 | cube | 0.2355 | 0.1956 | +0.0399 [-0.0016, +0.1099] |
| full | 8×8×8 | outpaint | 0.2264 | 0.1970 | +0.0294 [-0.0068, +0.0673] |
| full | 8×8×8 | matched | 0.2343 | 0.2236 | +0.0107 [-0.0438, +0.0770] |
| full | 4×8×8 | scratch | 0.2349 | 0.1895 | +0.0454 [+0.0104, +0.0830] |
| full | 4×8×8 | outpaint | 0.2360 | 0.1911 | +0.0449 [+0.0095, +0.0803] |
| full | 4×8×8 | matched | 0.2579 | 0.1951 | +0.0628 [+0.0140, +0.1260] |

The thinner tokens increase attention compute. Intervals use the same 500 spatial block resamples within this one exposed fragment and average the fixed seeds.

The benchmark covers an exposed sheet at 9.72 µm after resampling. It measures transfer to a physically distinct specimen and registration to optical ink in this area. [Locked fragment protocol](fragment_protocol.md) · [EduceLab-Scrolls methods](https://arxiv.org/html/2304.02084)
