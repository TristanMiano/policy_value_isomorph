# Control results

The original learned a fixed twisting force (torque) from a rule that corrects tilt and motion. When alternatives are offered it selects the nearest torque. The query reference asks it at decision time. Local copying averages commands at nearby training states. Menu fitting learns the preferred command from winners of restricted choices. Physical-return fitting chooses the torque predicted to earn the most reward over 12 steps, with the original continuing after the first step. Each reconstruction selects on a 33-torque grid, breaking ties toward lower torque.

Each row uses 16 independent original controllers or forecasters, two independent data collections per original, and two fits per collection. Per split, use 160 independently drawn test states with five fresh alternatives and 48 new physical episodes. The four fits share 96 additional test states for measuring changes between fits. Each original receives equal weight. A spread after ± is the sample standard deviation across originals. A paired difference subtracts the reference on the same cases before averaging. Intervals estimate the mean difference at 95% confidence. The two-sided p-value compares the paired mean with zero. Adjusted p-values use Holm's correction across the two primary comparisons, and separately across the secondary contrasts. A dash indicates a reference row, an exact identity or an undefined sampling test. [Methods and definitions](../PROTOCOL.md) · [Frozen precision and power](design.json) · [Independent repeated measurements](repeats.json)

## Planned comparisons

| Comparison | Measure | Difference ± spread | 95% interval | Target / attained half-width | Raw / adjusted p |
|---|---|---:|---:|---:|---:|
| Fit observed menu choices minus Copy nearby commands | Average absolute distance from the original command or forecast (smaller copies better) | 0.03079 ± 0.009596 | [0.02568, 0.03591] | 0.035 / 0.005113 | 1.712e-09 / 1.712e-09 |
| Fit 12-step physical returns minus Copy nearby commands | Total physical reward over 40 steps (higher is better) | 8.736 ± 1.847 | [7.752, 9.72] | 3 / 0.9841 | 7.037e-12 / 1.407e-11 |

## Average absolute distance from the original command or forecast (smaller copies better)

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original, choose on grid | 0.02735 ± 0.001463 | Copy nearby commands | -0.02704 ± 0.004037 | [-0.02919, -0.02489] | 4.416e-14 / 7.507e-13 |
| Copy nearby commands | 0.05439 ± 0.004278 | — | — | — | — |
| Fit observed menu choices | 0.08518 ± 0.00857 | Copy nearby commands | 0.03079 ± 0.009596 | [0.02568, 0.03591] | 1.712e-09 / 2.397e-08 |
| Fit 12-step physical returns | 0.4066 ± 0.0245 | Copy nearby commands | 0.3522 ± 0.02137 | [0.3408, 0.3636] | 6.795e-20 / 1.359e-18 |
| Original continuous command | 0 ± 0 | Copy nearby commands | -0.05439 ± 0.004278 | [-0.05667, -0.05211] | 3.28e-18 / 6.231e-17 |

## Total physical reward over 40 steps (higher is better)

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original, choose on grid | -51.17 ± 8.451 | Copy nearby commands | -2.234 ± 4.205 | [-4.475, 0.006607] | 0.0506 / 0.3036 |
| Copy nearby commands | -48.93 ± 7.992 | — | — | — | — |
| Fit observed menu choices | -54.06 ± 8.783 | Copy nearby commands | -5.128 ± 3.586 | [-7.039, -3.217] | 4.052e-05 / 0.0002836 |
| Fit 12-step physical returns | -40.2 ± 7.004 | Copy nearby commands | 8.736 ± 1.847 | [7.752, 9.72] | 7.037e-12 / 1.056e-10 |
| Original continuous command | -50 ± 8.341 | Copy nearby commands | -1.064 ± 4.138 | [-3.269, 1.141] | 0.3202 / 1 |

## Average absolute distance from the original's restricted choice (smaller copies better)

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original, choose on grid | 0 ± 0 | Copy nearby commands | -0.02652 ± 0.01048 | [-0.0321, -0.02093] | 4.287e-08 / 4.715e-07 |
| Copy nearby commands | 0.02652 ± 0.01048 | — | — | — | — |
| Fit observed menu choices | 0.02841 ± 0.009226 | Copy nearby commands | 0.001892 ± 0.01313 | [-0.005107, 0.00889] | 0.5731 / 1 |
| Fit 12-step physical returns | 0.166 ± 0.01869 | Copy nearby commands | 0.1394 ± 0.01681 | [0.1305, 0.1484] | 1.881e-15 / 3.386e-14 |
| Original continuous command | 0 ± 0 | Copy nearby commands | -0.02652 ± 0.01048 | [-0.0321, -0.02093] | 4.287e-08 / 4.715e-07 |

## Curvature at zero torque (change in slope per unit torque, in each score's own units)

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original, choose on grid | -2 ± 2.272e-15 | Copy nearby commands | 1.024e-14 ± 3.131e-15 | [8.574e-15, 1.191e-14] | — / — |
| Copy nearby commands | -2 ± 2.474e-15 | — | — | — | — |
| Fit observed menu choices | -2 ± 1.594e-15 | Copy nearby commands | -1.874e-15 ± 2.687e-15 | [-3.305e-15, -4.419e-16] | — / — |
| Fit 12-step physical returns | -0.129 ± 0.003872 | — | — | — | — |

## Fraction of local slopes pointing toward the original command

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original, choose on grid | 1 ± 0 | Copy nearby commands | 0.01016 ± 0.005874 | [0.007026, 0.01329] | 4.927e-06 / 4.435e-05 |
| Copy nearby commands | 0.9898 ± 0.005874 | — | — | — | — |
| Fit observed menu choices | 0.9915 ± 0.005818 | Copy nearby commands | 0.00166 ± 0.003931 | [-0.0004345, 0.003755] | 0.1118 / 0.5591 |
| Fit 12-step physical returns | 0.9722 ± 0.01105 | Copy nearby commands | -0.01768 ± 0.01076 | [-0.02341, -0.01194] | 8.878e-06 / 7.102e-05 |

## Average distance on the same cases between pairs of independent fits or data splits

| Method | Mean ± spread | Reference | Paired change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Query original, choose on grid | 0 ± 0 | Copy nearby commands | -0.03592 ± 0.006267 | [-0.03926, -0.03258] | 4.329e-13 / 6.927e-12 |
| Copy nearby commands | 0.03592 ± 0.006267 | — | — | — | — |
| Fit observed menu choices | 0.07528 ± 0.01155 | Copy nearby commands | 0.03936 ± 0.01414 | [0.03183, 0.0469] | 1.194e-08 / 1.553e-07 |
| Fit 12-step physical returns | 0.1062 ± 0.02464 | Copy nearby commands | 0.07026 ± 0.02624 | [0.05627, 0.08424] | 2.015e-08 / 2.418e-07 |
