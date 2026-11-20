Against the human labels of pherc0841_w00 (inside the labelled mask): AUC / average precision.

| Map | whole mask | cells with no letters (argus <= 0) | cells with letters (argus >= 0.10) | AUC w00 |
|---|---|---|---|---|
| argus256 | 0.918 / 0.802 | 0.943 / 0.465 | 0.909 / 0.785 | 0.918 |
| argus256, traced fold A | 0.933 / 0.804 | 0.959 / 0.587 | 0.934 / 0.791 | 0.933 |
| argus256, mean of map and tracing A | 0.923 / 0.812 | 0.949 / 0.504 | 0.914 / 0.796 | 0.923 |
| argus256, traced fold B | 0.940 / 0.808 | 0.969 / 0.613 | 0.943 / 0.799 | 0.940 |
| argus256, mean of map and tracing B | 0.925 / 0.812 | 0.952 / 0.514 | 0.917 / 0.797 | 0.925 |
| argus256, Gaussian blur sigma 4 px (control) | 0.920 / 0.804 | 0.947 / 0.478 | 0.911 / 0.787 | 0.920 |
| argus256, Gaussian blur sigma 8 px (control) | 0.922 / 0.807 | 0.955 / 0.486 | 0.914 / 0.788 | 0.922 |
| argus256, Gaussian blur sigma 16 px (control) | 0.926 / 0.803 | 0.962 / 0.484 | 0.922 / 0.785 | 0.926 |
| argus256, Gaussian blur sigma 32 px (control) | 0.925 / 0.763 | 0.965 / 0.433 | 0.927 / 0.743 | 0.925 |
| argus256, grey dilation 9 px (control) | 0.921 / 0.803 | 0.955 / 0.478 | 0.914 / 0.789 | 0.921 |
| argus256, grey dilation 17 px (control) | 0.923 / 0.801 | 0.965 / 0.473 | 0.917 / 0.789 | 0.923 |
| argus256, grey dilation 33 px (control) | 0.923 / 0.782 | 0.976 / 0.457 | 0.921 / 0.774 | 0.923 |
| argus256tta | 0.923 / 0.807 | 0.913 / 0.361 | 0.919 / 0.792 | 0.923 |
| argus256tta, traced fold A | 0.928 / 0.812 | 0.925 / 0.539 | 0.928 / 0.799 | 0.928 |
| argus256tta, mean of map and tracing A | 0.927 / 0.815 | 0.919 / 0.404 | 0.922 / 0.801 | 0.927 |
| argus256tta, traced fold B | 0.939 / 0.818 | 0.962 / 0.555 | 0.942 / 0.809 | 0.939 |
| argus256tta, mean of map and tracing B | 0.927 / 0.815 | 0.923 / 0.424 | 0.924 / 0.801 | 0.927 |
| argus256tta, Gaussian blur sigma 4 px (control) | 0.924 / 0.808 | 0.920 / 0.371 | 0.920 / 0.792 | 0.924 |
| argus256tta, Gaussian blur sigma 8 px (control) | 0.926 / 0.809 | 0.933 / 0.380 | 0.923 / 0.793 | 0.926 |
| argus256tta, Gaussian blur sigma 16 px (control) | 0.929 / 0.805 | 0.953 / 0.375 | 0.928 / 0.788 | 0.929 |
| argus256tta, Gaussian blur sigma 32 px (control) | 0.926 / 0.770 | 0.958 / 0.332 | 0.931 / 0.752 | 0.926 |
| argus256tta, grey dilation 9 px (control) | 0.926 / 0.808 | 0.932 / 0.378 | 0.923 / 0.796 | 0.926 |
| argus256tta, grey dilation 17 px (control) | 0.927 / 0.805 | 0.948 / 0.382 | 0.925 / 0.796 | 0.927 |
| argus256tta, grey dilation 33 px (control) | 0.926 / 0.786 | 0.968 / 0.382 | 0.927 / 0.780 | 0.926 |
| argus_rev | 0.518 / 0.237 | 0.643 / 0.036 | 0.530 / 0.225 | 0.518 |
| argus_rev, traced fold B | 0.475 / 0.221 | 0.666 / 0.037 | 0.477 / 0.201 | 0.475 |

Letter score on the 0 frames (1 cm, stride 256) that are >= 90% labelled: the label drawing itself fold A +nan / fold B +nan (share >= 0.10: nan% / nan%); the argus map on the same frames +nan / +nan (share >= 0.10: nan% / nan%); correlation label vs argus score over frames +nan (fold A).
