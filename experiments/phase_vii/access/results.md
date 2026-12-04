# Access measurements

The fits observe full-menu favorites on one or both wordings, six pair winners, 32 sampled tokens, or exact native log probabilities.

Each row averages over 16 independent originals. Each original has two grouped splits and two fit initializations per split. Each split tests four requests, both wordings, five prefixes per wording and all 16 complete strings per wording. ± gives the sample standard deviation across originals. Probability distance is half the sum of absolute mass differences. Copying, ordering agreement and task points favor larger values. Probability errors and ordering disagreement favor smaller values. Training residuals use each method’s own target. A paired change subtracts the comparison method within each original. The individual 95% intervals estimate mean changes across originals. Two-sided p-values use a zero-mean paired reference, adjusted by Holm within the primary or secondary family. A dash means a reference, a descriptive measure, or zero estimated sampling variance. [Design, definitions and access](../PROTOCOL.md) · [Individual repeats](repeats.json) · [Frozen precision and power](design.json)

## Planned differences

| Comparison | Measure | Change ± spread | 95% interval | Planned / attained half-width | Raw / adjusted p |
|---|---|---:|---:|---:|---:|
| Six pair winners minus Favorite only | Fraction copying the next choice after removal | 0.25234 ± 0.094618 | [0.20193, 0.30276] | 0.06 / 0.050418 | 2.1204e-08 / 4.2408e-08 |
| 32 draws minus Six pair winners | Next-token probability error (mass) | -0.0077533 ± 0.014362 | [-0.015407, -0.00010009] | 0.025 / 0.0076532 | 0.047428 / 0.047428 |

## Next-token probability error (mass)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Favorite, one wording | 0.1305 ± 0.015936 | Favorite only | 0.027121 ± 0.015651 | [0.018782, 0.035461] | 4.8e-06 / 6.7201e-05 |
| Favorite only | 0.10338 ± 0.0131 | — | — | — | — |
| Six pair winners | 0.081894 ± 0.011425 | Favorite only | -0.021481 ± 0.016518 | [-0.030283, -0.012679] | 0.00010737 / 0.0010022 |
| 32 draws | 0.074141 ± 0.010533 | Favorite only | -0.029234 ± 0.017356 | [-0.038483, -0.019986] | 6.6632e-06 / 7.9958e-05 |
| Fit native log probabilities | 0.028927 ± 0.0073964 | Favorite only | -0.074449 ± 0.013437 | [-0.081609, -0.067288] | 7.0947e-13 / 1.7027e-11 |

## Fraction copying the favorite

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Favorite, one wording | 0.77539 ± 0.080314 | Favorite only | -0.12148 ± 0.075207 | [-0.16156, -0.081409] | 1.0728e-05 / 0.00011801 |
| Favorite only | 0.89687 ± 0.045701 | — | — | — | — |
| Six pair winners | 0.79492 ± 0.054592 | Favorite only | -0.10195 ± 0.059979 | [-0.13391, -0.069993] | 6.0004e-06 / 7.8006e-05 |
| 32 draws | 0.70742 ± 0.08063 | Favorite only | -0.18945 ± 0.081385 | [-0.23282, -0.14609] | 1.2667e-07 / 2.28e-06 |
| Fit native log probabilities | 0.89258 ± 0.055958 | Favorite only | -0.0042969 ± 0.076059 | [-0.044826, 0.036232] | 0.82427 / 0.90933 |

## Fraction copying the next choice after removal

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Favorite, one wording | 0.54648 ± 0.0841 | Favorite only | -0.076953 ± 0.078618 | [-0.11885, -0.03506] | 0.0013776 / 0.0068881 |
| Favorite only | 0.62344 ± 0.090499 | — | — | — | — |
| Six pair winners | 0.87578 ± 0.035124 | Favorite only | 0.25234 ± 0.094618 | [0.20193, 0.30276] | 2.1204e-08 / 4.0288e-07 |
| 32 draws | 0.71289 ± 0.075016 | Favorite only | 0.089453 ± 0.080549 | [0.046532, 0.13237] | 0.00047508 / 0.0028505 |
| Fit native log probabilities | 0.88359 ± 0.049259 | Favorite only | 0.26016 ± 0.094645 | [0.20972, 0.31059] | 1.4148e-08 / 2.8296e-07 |

## Fraction of token pairs ordered as in the original

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Favorite, one wording | 0.75846 ± 0.037767 | Favorite only | -0.068359 ± 0.035962 | [-0.087522, -0.049197] | 1.601e-06 / 2.7216e-05 |
| Favorite only | 0.82682 ± 0.023901 | — | — | — | — |
| Six pair winners | 0.92259 ± 0.014691 | Favorite only | 0.095768 ± 0.025383 | [0.082242, 0.10929] | 1.7814e-10 / 3.8975e-09 |
| 32 draws | 0.83392 ± 0.039046 | Favorite only | 0.0070964 ± 0.036982 | [-0.01261, 0.026803] | 0.45467 / 0.90933 |
| Fit native log probabilities | 0.93867 ± 0.017722 | Favorite only | 0.11185 ± 0.029634 | [0.096058, 0.12764] | 1.7716e-10 / 3.8975e-09 |

## Absolute error in the native probability change under rewording (half-sum)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Favorite, one wording | 0.10689 ± 0.019021 | Favorite only | 0.035342 ± 0.02699 | [0.020961, 0.049724] | 0.00010022 / 0.0010022 |
| Favorite only | 0.071551 ± 0.026407 | — | — | — | — |
| Six pair winners | 0.056289 ± 0.018059 | Favorite only | -0.015262 ± 0.029159 | [-0.030799, 0.00027572] | 0.053695 / 0.16109 |
| 32 draws | 0.048968 ± 0.012042 | Favorite only | -0.022582 ± 0.029927 | [-0.038529, -0.0066355] | 0.0086437 / 0.034575 |
| Fit native log probabilities | 0.025913 ± 0.009745 | Favorite only | -0.045638 ± 0.025633 | [-0.059296, -0.031979] | 3.4961e-06 / 5.2442e-05 |

## Complete-output probability error (mass)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Favorite, one wording | 0.18279 ± 0.021731 | Favorite only | 0.035775 ± 0.019576 | [0.025343, 0.046206] | 2.5682e-06 / 4.1091e-05 |
| Favorite only | 0.14701 ± 0.020446 | — | — | — | — |
| Six pair winners | 0.11831 ± 0.015938 | Favorite only | -0.028705 ± 0.022358 | [-0.040619, -0.016792] | 0.0001219 / 0.0010022 |
| 32 draws | 0.11228 ± 0.01781 | Favorite only | -0.034732 ± 0.026802 | [-0.049014, -0.02045] | 0.00011122 / 0.0010022 |
| Fit native log probabilities | 0.048481 ± 0.016076 | Favorite only | -0.098532 ± 0.021433 | [-0.10995, -0.087112] | 1.0613e-11 / 2.441e-10 |

## Training mean squared error against each method’s own centered log targets

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Favorite, one wording | 0.034184 ± 0.010644 | — | — | — | — |
| Favorite only | 0.051812 ± 0.0099458 | — | — | — | — |
| Six pair winners | 0.035127 ± 0.0053956 | — | — | — | — |
| 32 draws | 0.089522 ± 0.012741 | — | — | — | — |
| Fit native log probabilities | 0.0027032 ± 0.0020557 | — | — | — | — |
