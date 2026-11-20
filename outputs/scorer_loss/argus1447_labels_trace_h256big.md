Against the human labels of pherc1447_ymn_w058 + pherc1447_ymn_w060 (inside the labelled mask): AUC / average precision.

| Map | whole mask | cells with no letters (argus <= 0) | cells with letters (argus >= 0.10) | AUC w058 | AUC w060 |
|---|---|---|---|---|---|
| argus256 | 0.825 / 0.698 | 0.742 / 0.514 | 0.882 / 0.768 | 0.870 | 0.780 |
| argus256, traced fold A | 0.841 / 0.712 | 0.699 / 0.496 | 0.898 / 0.778 | 0.873 | 0.798 |
| argus256, mean of map and tracing A | 0.836 / 0.711 | 0.744 / 0.518 | 0.887 / 0.777 | 0.873 | 0.795 |
| argus256, traced fold B | 0.829 / 0.699 | 0.669 / 0.476 | 0.893 / 0.766 | 0.870 | 0.782 |
| argus256, mean of map and tracing B | 0.831 / 0.707 | 0.738 / 0.515 | 0.887 / 0.775 | 0.873 | 0.788 |
| argus256, Gaussian blur sigma 4 px (control) | 0.825 / 0.700 | 0.743 / 0.514 | 0.883 / 0.770 | 0.870 | 0.781 |
| argus256, Gaussian blur sigma 8 px (control) | 0.825 / 0.699 | 0.742 / 0.511 | 0.884 / 0.771 | 0.871 | 0.780 |
| argus256, Gaussian blur sigma 16 px (control) | 0.819 / 0.691 | 0.735 / 0.500 | 0.885 / 0.767 | 0.868 | 0.774 |
| argus256, Gaussian blur sigma 32 px (control) | 0.799 / 0.655 | 0.705 / 0.460 | 0.877 / 0.736 | 0.857 | 0.750 |
| argus256, grey dilation 9 px (control) | 0.822 / 0.696 | 0.735 / 0.509 | 0.884 / 0.770 | 0.868 | 0.779 |
| argus256, grey dilation 17 px (control) | 0.820 / 0.692 | 0.730 / 0.505 | 0.885 / 0.768 | 0.867 | 0.778 |
| argus256, grey dilation 33 px (control) | 0.813 / 0.675 | 0.723 / 0.491 | 0.883 / 0.756 | 0.863 | 0.772 |
| argus256tta | 0.831 / 0.700 | 0.738 / 0.535 | 0.870 / 0.747 | 0.872 | 0.792 |
| argus256tta, traced fold A | 0.842 / 0.716 | 0.692 / 0.503 | 0.884 / 0.763 | 0.872 | 0.804 |
| argus256tta, mean of map and tracing A | 0.838 / 0.712 | 0.734 / 0.533 | 0.875 / 0.756 | 0.875 | 0.800 |
| argus256tta, traced fold B | 0.834 / 0.707 | 0.671 / 0.478 | 0.882 / 0.759 | 0.871 | 0.794 |
| argus256tta, mean of map and tracing B | 0.835 / 0.709 | 0.730 / 0.523 | 0.875 / 0.756 | 0.875 | 0.796 |
| argus256tta, Gaussian blur sigma 4 px (control) | 0.831 / 0.701 | 0.738 / 0.535 | 0.870 / 0.748 | 0.872 | 0.792 |
| argus256tta, Gaussian blur sigma 8 px (control) | 0.830 / 0.699 | 0.736 / 0.533 | 0.871 / 0.747 | 0.872 | 0.791 |
| argus256tta, Gaussian blur sigma 16 px (control) | 0.823 / 0.690 | 0.728 / 0.526 | 0.870 / 0.739 | 0.869 | 0.784 |
| argus256tta, Gaussian blur sigma 32 px (control) | 0.802 / 0.654 | 0.701 / 0.495 | 0.859 / 0.710 | 0.856 | 0.759 |
| argus256tta, grey dilation 9 px (control) | 0.829 / 0.698 | 0.733 / 0.530 | 0.872 / 0.749 | 0.871 | 0.790 |
| argus256tta, grey dilation 17 px (control) | 0.826 / 0.693 | 0.728 / 0.524 | 0.872 / 0.748 | 0.870 | 0.788 |
| argus256tta, grey dilation 33 px (control) | 0.818 / 0.675 | 0.717 / 0.509 | 0.869 / 0.734 | 0.864 | 0.780 |
| argus_rev | 0.480 / 0.233 | 0.466 / 0.215 | 0.400 / 0.205 | 0.468 | 0.497 |
| argus_rev, traced fold B | 0.496 / 0.244 | 0.501 / 0.239 | 0.402 / 0.203 | 0.486 | 0.507 |

Letter score on the 9 frames (1 cm, stride 256) that are >= 90% labelled: the label drawing itself fold A +0.177 / fold B +0.190 (share >= 0.10: 100% / 100%); the argus map on the same frames +0.086 / +0.084 (share >= 0.10: 56% / 33%); correlation label vs argus score over frames -0.13 (fold A).
