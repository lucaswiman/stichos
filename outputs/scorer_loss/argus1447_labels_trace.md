Against the refined human labels of PHerc. 1447 w058 + w060 (inside the certainty mask): AUC / average precision.

| Map | whole mask | cells with no letters (argus <= 0) | cells with letters (argus >= 0.10) | AUC w058 | AUC w060 |
|---|---|---|---|---|---|
| argus | 0.810 / 0.670 | 0.680 / 0.482 | 0.860 / 0.719 | 0.856 | 0.760 |
| argus, traced fold A | 0.836 / 0.696 | 0.718 / 0.524 | 0.892 / 0.759 | 0.877 | 0.788 |
| argus, mean of map and tracing A | 0.832 / 0.692 | 0.721 / 0.523 | 0.874 / 0.743 | 0.867 | 0.789 |
| argus, traced fold B | 0.830 / 0.684 | 0.709 / 0.515 | 0.892 / 0.743 | 0.869 | 0.786 |
| argus, mean of map and tracing B | 0.824 / 0.684 | 0.704 / 0.505 | 0.874 / 0.738 | 0.864 | 0.778 |
| argus, Gaussian blur sigma 4 px (control) | 0.811 / 0.672 | 0.682 / 0.484 | 0.861 / 0.722 | 0.857 | 0.761 |
| argus, Gaussian blur sigma 8 px (control) | 0.812 / 0.674 | 0.684 / 0.486 | 0.863 / 0.727 | 0.858 | 0.761 |
| argus, Gaussian blur sigma 16 px (control) | 0.810 / 0.674 | 0.685 / 0.490 | 0.867 / 0.733 | 0.859 | 0.757 |
| argus, Gaussian blur sigma 32 px (control) | 0.796 / 0.652 | 0.670 / 0.476 | 0.865 / 0.723 | 0.853 | 0.738 |
| argus, grey dilation 9 px (control) | 0.809 / 0.668 | 0.677 / 0.480 | 0.861 / 0.720 | 0.856 | 0.759 |
| argus, grey dilation 17 px (control) | 0.808 / 0.665 | 0.677 / 0.479 | 0.861 / 0.718 | 0.855 | 0.758 |
| argus, grey dilation 33 px (control) | 0.804 / 0.653 | 0.679 / 0.475 | 0.860 / 0.711 | 0.852 | 0.754 |
| tequila | 0.707 / 0.521 | 0.620 / 0.341 | 0.783 / 0.620 | 0.758 | 0.657 |
| tequila, traced fold A | 0.734 / 0.512 | 0.615 / 0.348 | 0.819 / 0.649 | 0.804 | 0.646 |
| tequila, mean of map and tracing A | 0.730 / 0.533 | 0.633 / 0.357 | 0.810 / 0.651 | 0.792 | 0.654 |
| tequila, traced fold B | 0.721 / 0.502 | 0.617 / 0.324 | 0.805 / 0.650 | 0.790 | 0.643 |
| tequila, mean of map and tracing B | 0.724 / 0.526 | 0.628 / 0.338 | 0.810 / 0.654 | 0.790 | 0.650 |
| tequila, Gaussian blur sigma 4 px (control) | 0.712 / 0.527 | 0.626 / 0.344 | 0.789 / 0.627 | 0.764 | 0.661 |
| tequila, Gaussian blur sigma 8 px (control) | 0.716 / 0.532 | 0.629 / 0.347 | 0.796 / 0.634 | 0.770 | 0.664 |
| tequila, Gaussian blur sigma 16 px (control) | 0.725 / 0.545 | 0.631 / 0.355 | 0.811 / 0.650 | 0.784 | 0.668 |
| tequila, Gaussian blur sigma 32 px (control) | 0.727 / 0.551 | 0.622 / 0.374 | 0.828 / 0.662 | 0.795 | 0.663 |
| tequila, grey dilation 9 px (control) | 0.709 / 0.524 | 0.616 / 0.338 | 0.787 / 0.625 | 0.761 | 0.658 |
| tequila, grey dilation 17 px (control) | 0.711 / 0.527 | 0.613 / 0.338 | 0.792 / 0.629 | 0.765 | 0.659 |
| tequila, grey dilation 33 px (control) | 0.715 / 0.529 | 0.610 / 0.338 | 0.800 / 0.634 | 0.772 | 0.661 |
| v8in | 0.833 / 0.678 | 0.753 / 0.509 | 0.866 / 0.709 | 0.863 | 0.810 |
| v8in, traced fold A | 0.833 / 0.636 | 0.779 / 0.531 | 0.870 / 0.728 | 0.857 | 0.805 |
| v8in, mean of map and tracing A | 0.845 / 0.692 | 0.786 / 0.546 | 0.876 / 0.736 | 0.868 | 0.821 |
| v8in, traced fold B | 0.833 / 0.642 | 0.780 / 0.555 | 0.871 / 0.743 | 0.861 | 0.804 |
| v8in, mean of map and tracing B | 0.844 / 0.695 | 0.785 / 0.562 | 0.876 / 0.748 | 0.869 | 0.818 |
| v8in, Gaussian blur sigma 4 px (control) | 0.838 / 0.687 | 0.760 / 0.516 | 0.870 / 0.719 | 0.867 | 0.816 |
| v8in, Gaussian blur sigma 8 px (control) | 0.843 / 0.696 | 0.767 / 0.524 | 0.875 / 0.731 | 0.873 | 0.822 |
| v8in, Gaussian blur sigma 16 px (control) | 0.849 / 0.708 | 0.779 / 0.539 | 0.884 / 0.754 | 0.882 | 0.830 |
| v8in, Gaussian blur sigma 32 px (control) | 0.837 / 0.684 | 0.773 / 0.512 | 0.880 / 0.752 | 0.879 | 0.816 |
| v8in, grey dilation 9 px (control) | 0.837 / 0.685 | 0.759 / 0.516 | 0.869 / 0.715 | 0.866 | 0.817 |
| v8in, grey dilation 17 px (control) | 0.840 / 0.689 | 0.764 / 0.523 | 0.871 / 0.720 | 0.869 | 0.821 |
| v8in, grey dilation 33 px (control) | 0.842 / 0.691 | 0.768 / 0.530 | 0.873 / 0.724 | 0.872 | 0.827 |
| ymnloo | 0.808 / 0.634 | 0.750 / 0.509 | 0.831 / 0.657 | 0.846 | 0.803 |
| ymnloo, traced fold A | 0.844 / 0.654 | 0.795 / 0.518 | 0.866 / 0.734 | 0.870 | 0.819 |
| ymnloo, mean of map and tracing A | 0.845 / 0.688 | 0.800 / 0.540 | 0.863 / 0.737 | 0.873 | 0.826 |
| ymnloo, traced fold B | 0.842 / 0.655 | 0.796 / 0.518 | 0.863 / 0.727 | 0.871 | 0.818 |
| ymnloo, mean of map and tracing B | 0.841 / 0.680 | 0.798 / 0.535 | 0.858 / 0.725 | 0.872 | 0.823 |
| ymnloo, Gaussian blur sigma 4 px (control) | 0.812 / 0.643 | 0.757 / 0.513 | 0.836 / 0.671 | 0.851 | 0.808 |
| ymnloo, Gaussian blur sigma 8 px (control) | 0.816 / 0.650 | 0.764 / 0.517 | 0.841 / 0.684 | 0.856 | 0.814 |
| ymnloo, Gaussian blur sigma 16 px (control) | 0.818 / 0.653 | 0.777 / 0.520 | 0.848 / 0.703 | 0.864 | 0.821 |
| ymnloo, Gaussian blur sigma 32 px (control) | 0.795 / 0.604 | 0.772 / 0.481 | 0.835 / 0.688 | 0.853 | 0.805 |
| ymnloo, grey dilation 9 px (control) | 0.812 / 0.645 | 0.757 / 0.520 | 0.835 / 0.670 | 0.851 | 0.808 |
| ymnloo, grey dilation 17 px (control) | 0.816 / 0.653 | 0.763 / 0.533 | 0.839 / 0.680 | 0.855 | 0.813 |
| ymnloo, grey dilation 33 px (control) | 0.820 / 0.663 | 0.773 / 0.550 | 0.845 / 0.698 | 0.862 | 0.818 |
| argus_rev | 0.480 / 0.233 | 0.466 / 0.215 | 0.400 / 0.205 | 0.468 | 0.497 |
| argus_rev, traced fold B | 0.493 / 0.243 | 0.501 / 0.231 | 0.399 / 0.201 | 0.485 | 0.506 |

Letter score on the 9 frames (1 cm, stride 256) that are >= 90% labelled: the label drawing itself fold A +0.177 / fold B +0.190 (share >= 0.10: 100% / 100%); the argus map on the same frames +0.086 / +0.084 (share >= 0.10: 56% / 33%); correlation label vs argus score over frames -0.13 (fold A).
