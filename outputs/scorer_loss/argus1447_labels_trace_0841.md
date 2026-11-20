Against the human labels of pherc0841_w00 (inside the labelled mask): AUC / average precision.

| Map | whole mask | cells with no letters (argus <= 0) | cells with letters (argus >= 0.10) | AUC w00 |
|---|---|---|---|---|
| argus | 0.894 / 0.756 | 0.929 / 0.470 | 0.889 / 0.738 | 0.894 |
| argus, traced fold A | 0.922 / 0.797 | 0.949 / 0.536 | 0.927 / 0.795 | 0.922 |
| argus, mean of map and tracing A | 0.902 / 0.775 | 0.937 / 0.518 | 0.899 / 0.761 | 0.902 |
| argus, traced fold B | 0.928 / 0.795 | 0.956 / 0.510 | 0.935 / 0.800 | 0.928 |
| argus, mean of map and tracing B | 0.905 / 0.777 | 0.939 / 0.505 | 0.902 / 0.767 | 0.905 |
| argus, Gaussian blur sigma 4 px (control) | 0.895 / 0.759 | 0.933 / 0.476 | 0.890 / 0.740 | 0.895 |
| argus, Gaussian blur sigma 8 px (control) | 0.897 / 0.763 | 0.940 / 0.464 | 0.893 / 0.743 | 0.897 |
| argus, Gaussian blur sigma 16 px (control) | 0.902 / 0.768 | 0.952 / 0.397 | 0.900 / 0.748 | 0.902 |
| argus, Gaussian blur sigma 32 px (control) | 0.905 / 0.743 | 0.957 / 0.236 | 0.909 / 0.721 | 0.905 |
| argus, grey dilation 9 px (control) | 0.895 / 0.757 | 0.944 / 0.507 | 0.892 / 0.742 | 0.895 |
| argus, grey dilation 17 px (control) | 0.896 / 0.755 | 0.957 / 0.546 | 0.894 / 0.743 | 0.896 |
| argus, grey dilation 33 px (control) | 0.895 / 0.743 | 0.974 / 0.654 | 0.896 / 0.737 | 0.895 |
| tequila | 0.717 / 0.509 | 0.624 / 0.067 | 0.706 / 0.446 | 0.717 |
| tequila, traced fold A | 0.763 / 0.567 | 0.862 / 0.181 | 0.749 / 0.501 | 0.763 |
| tequila, mean of map and tracing A | 0.749 / 0.556 | 0.775 / 0.142 | 0.733 / 0.487 | 0.749 |
| tequila, traced fold B | 0.766 / 0.563 | 0.870 / 0.201 | 0.756 / 0.489 | 0.766 |
| tequila, mean of map and tracing B | 0.749 / 0.560 | 0.779 / 0.159 | 0.737 / 0.490 | 0.749 |
| tequila, Gaussian blur sigma 4 px (control) | 0.721 / 0.513 | 0.641 / 0.067 | 0.709 / 0.450 | 0.721 |
| tequila, Gaussian blur sigma 8 px (control) | 0.727 / 0.519 | 0.678 / 0.070 | 0.715 / 0.455 | 0.727 |
| tequila, Gaussian blur sigma 16 px (control) | 0.741 / 0.537 | 0.788 / 0.095 | 0.728 / 0.473 | 0.741 |
| tequila, Gaussian blur sigma 32 px (control) | 0.758 / 0.560 | 0.912 / 0.262 | 0.746 / 0.489 | 0.758 |
| tequila, grey dilation 9 px (control) | 0.725 / 0.519 | 0.666 / 0.102 | 0.714 / 0.455 | 0.725 |
| tequila, grey dilation 17 px (control) | 0.733 / 0.527 | 0.724 / 0.143 | 0.723 / 0.463 | 0.733 |
| tequila, grey dilation 33 px (control) | 0.747 / 0.538 | 0.836 / 0.227 | 0.739 / 0.474 | 0.747 |
| ink9um | 0.758 / 0.570 | 0.153 / 0.016 | 0.745 / 0.509 | 0.758 |
| ink9um, traced fold A | 0.818 / 0.639 | 0.324 / 0.019 | 0.817 / 0.581 | 0.818 |
| ink9um, mean of map and tracing A | 0.791 / 0.623 | 0.132 / 0.015 | 0.783 / 0.565 | 0.791 |
| ink9um, traced fold B | 0.811 / 0.634 | 0.377 / 0.021 | 0.806 / 0.580 | 0.811 |
| ink9um, mean of map and tracing B | 0.791 / 0.624 | 0.136 / 0.015 | 0.783 / 0.569 | 0.791 |
| ink9um, Gaussian blur sigma 4 px (control) | 0.762 / 0.574 | 0.138 / 0.015 | 0.749 / 0.513 | 0.762 |
| ink9um, Gaussian blur sigma 8 px (control) | 0.771 / 0.581 | 0.117 / 0.015 | 0.757 / 0.521 | 0.771 |
| ink9um, Gaussian blur sigma 16 px (control) | 0.790 / 0.597 | 0.086 / 0.015 | 0.775 / 0.540 | 0.790 |
| ink9um, Gaussian blur sigma 32 px (control) | 0.821 / 0.612 | 0.126 / 0.015 | 0.807 / 0.560 | 0.821 |
| ink9um, grey dilation 9 px (control) | 0.766 / 0.579 | 0.137 / 0.015 | 0.752 / 0.517 | 0.766 |
| ink9um, grey dilation 17 px (control) | 0.773 / 0.588 | 0.124 / 0.016 | 0.758 / 0.524 | 0.773 |
| ink9um, grey dilation 33 px (control) | 0.787 / 0.599 | 0.103 / 0.016 | 0.770 / 0.533 | 0.787 |
| argus_rev | 0.518 / 0.237 | 0.643 / 0.036 | 0.530 / 0.225 | 0.518 |
| argus_rev, traced fold B | 0.475 / 0.221 | 0.666 / 0.037 | 0.477 / 0.201 | 0.475 |

Letter score on the 0 frames (1 cm, stride 256) that are >= 90% labelled: the label drawing itself fold A +nan / fold B +nan (share >= 0.10: nan% / nan%); the argus map on the same frames +nan / +nan (share >= 0.10: nan% / nan%); correlation label vs argus score over frames +nan (fold A).
