## Scroll 1 region 1: label AP of the UNTOUCHED (right) half after blurring the map
| map (step 100) | sigma 0 | sigma 4 | sigma 8 | sigma 16 | sigma 32 | best | gain over the starting map, both unblurred | gain, both at their best blur |
|---|---|---|---|---|---|---|---|---|
| weak model, before | 0.652 | 0.663 | 0.674 | 0.705 | 0.750 | 0.750 | +0.000 | +0.000 |
| Idea 5 + coarse agreement, seed 0 | 0.679 | 0.690 | 0.703 | 0.735 | 0.771 | 0.771 | +0.027 | +0.021 |
| same, seed 1 | 0.735 | 0.749 | 0.763 | 0.799 | 0.844 | 0.844 | +0.083 | +0.094 |
| same, seed 2 | 0.680 | 0.693 | 0.708 | 0.748 | 0.799 | 0.799 | +0.028 | +0.049 |
| same, seed 3 | 0.777 | 0.791 | 0.803 | 0.829 | 0.851 | 0.851 | +0.125 | +0.101 |
| Idea 5 gradient, seed 1 | 0.826 | 0.840 | 0.852 | 0.876 | 0.886 | 0.886 | +0.173 | +0.135 |
| pseudo-labels, seed 0 | 0.644 | 0.652 | 0.663 | 0.696 | 0.764 | 0.764 | -0.009 | +0.013 |
| pseudo-labels, seed 1 | 0.634 | 0.642 | 0.652 | 0.684 | 0.751 | 0.751 | -0.019 | +0.001 |
| real labels | 0.842 | 0.850 | 0.860 | 0.883 | 0.904 | 0.904 | +0.190 | +0.154 |

## Scroll 1 region 2: label AP of the UNTOUCHED (right) half after blurring the map
| map (step 100) | sigma 0 | sigma 4 | sigma 8 | sigma 16 | sigma 32 | best | gain over the starting map, both unblurred | gain, both at their best blur |
|---|---|---|---|---|---|---|---|---|
| weak model, before | 0.612 | 0.624 | 0.637 | 0.664 | 0.683 | 0.683 | +0.000 | +0.000 |
| Idea 5 + coarse agreement, seed 0 | 0.581 | 0.595 | 0.608 | 0.633 | 0.647 | 0.647 | -0.031 | -0.035 |
| same, seed 1 | 0.608 | 0.622 | 0.635 | 0.660 | 0.682 | 0.682 | -0.004 | -0.001 |
| same, seed 2 | 0.627 | 0.640 | 0.651 | 0.671 | 0.680 | 0.680 | +0.014 | -0.003 |
| same, seed 3 | 0.617 | 0.631 | 0.643 | 0.667 | 0.692 | 0.692 | +0.005 | +0.010 |
| Idea 5 gradient, seed 1 | 0.258 | 0.258 | 0.258 | 0.260 | 0.264 | 0.264 | -0.354 | -0.418 |
| pseudo-labels, seed 0 | 0.589 | 0.599 | 0.615 | 0.655 | 0.698 | 0.698 | -0.024 | +0.016 |
| pseudo-labels, seed 1 | 0.581 | 0.592 | 0.610 | 0.655 | 0.709 | 0.709 | -0.031 | +0.026 |
| real labels | 0.593 | 0.605 | 0.624 | 0.675 | 0.734 | 0.734 | -0.019 | +0.051 |

## Three other scrolls: mean label AP of the 24 held-out frames after blurring the map
| map (step 100) | sigma 0 | sigma 4 | sigma 8 | sigma 16 | sigma 32 | best | gain, both unblurred | gain, both at their best blur |
|---|---|---|---|---|---|---|---|---|
| public model, before | 0.606 | 0.609 | 0.614 | 0.624 | 0.625 | 0.625 | +0.000 | +0.000 |
| Idea 5 + coarse agreement, seed 2 | 0.642 | 0.649 | 0.657 | 0.670 | 0.667 | 0.670 | +0.036 | +0.045 |
| same, seed 3 | 0.650 | 0.657 | 0.665 | 0.677 | 0.676 | 0.677 | +0.044 | +0.053 |
| pseudo-labels, seed 0 | 0.677 | 0.683 | 0.691 | 0.702 | 0.701 | 0.702 | +0.071 | +0.077 |
| pseudo-labels, seed 1 | 0.640 | 0.648 | 0.657 | 0.668 | 0.668 | 0.668 | +0.034 | +0.044 |
