# Stability measurements

Two distinct menus per prefix cross both independently initialized fits. Each menu excludes one uniformly selected token. The same fitted model predicts on each menu. The same menu is used for both fits. The reference for native errors is the fit with all tokens offered.

Each row averages over 16 independent originals. Each original has two grouped splits and two fit initializations per split. Each split tests four requests, both wordings, five prefixes per wording and all 16 complete strings per wording. ± gives the sample standard deviation across originals. Probability distance is half the sum of absolute mass differences. Copying, ordering agreement and task points favor larger values. Probability errors and ordering disagreement favor smaller values. Training residuals use each method’s own target. A paired change subtracts the comparison method within each original. The individual 95% intervals estimate mean changes across originals. Two-sided p-values use a zero-mean paired reference, adjusted by Holm within the primary or secondary family. A dash means a reference, a descriptive measure, or zero estimated sampling variance. [Design, definitions and access](../PROTOCOL.md) · [Individual repeats](repeats.json) · [Frozen precision and power](design.json)

## Planned differences

| Comparison | Measure | Change ± spread | 95% interval | Planned / attained half-width | Raw / adjusted p |
|---|---|---:|---:|---:|---:|
| Change only candidate menus minus Change only initialization | Distance between the two generated output laws (mass) | 0.40207 ± 0.034271 | [0.38381, 0.42033] | 0.035 / 0.018262 | 1.0843e-17 / 2.1686e-17 |
| Change only candidate menus minus Change only initialization | Fraction of complete-output pairs changing order | 0.40511 ± 0.035066 | [0.38643, 0.4238] | 0.035 / 0.018685 | 1.3634e-17 / 2.1686e-17 |

## Distance between the two generated output laws (mass)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Change only candidate menus | 0.4818 ± 0.034292 | Change only initialization | 0.40207 ± 0.034271 | [0.38381, 0.42033] | 1.0843e-17 / 7.59e-17 |
| Change only initialization | 0.079734 ± 0.011988 | — | — | — | — |

## Fraction of token pairs changing order

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Change only candidate menus | 0.37096 ± 0.037096 | Change only initialization | 0.30286 ± 0.039645 | [0.28174, 0.32399] | 6.333e-15 / 3.1665e-14 |
| Change only initialization | 0.068099 ± 0.012105 | — | — | — | — |

## Fraction of complete-output pairs changing order

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Change only candidate menus | 0.44738 ± 0.032858 | Change only initialization | 0.40511 ± 0.035066 | [0.38643, 0.4238] | 1.3634e-17 / 8.1806e-17 |
| Change only initialization | 0.042269 ± 0.0088943 | — | — | — | — |

## Absolute change in distance between synonymous prompts’ output laws

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Change only candidate menus | 0.16834 ± 0.045826 | Change only initialization | 0.1393 ± 0.048009 | [0.11372, 0.16488] | 6.8135e-09 / 6.8135e-09 |
| Change only initialization | 0.029045 ± 0.0067541 | — | — | — | — |

## Variance across the crossed design (squared output probability)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Menu component | 0.0018659 ± 0.00024457 | — | — | — | — |
| Initialization component | 6.0206e-05 ± 2.2691e-05 | — | — | — | — |
| Menu–fit interaction | 2.0783e-05 ± 7.3287e-06 | — | — | — | — |
| Total four-cell variance | 0.0019469 ± 0.00024979 | — | — | — | — |

## Relative to native full distribution · Distance between the two generated output laws (mass)

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Fitted scores restricted to three offered tokens | 0.43664 ± 0.0115 | Fit with all tokens offered | 0.32515 ± 0.021158 | [0.31388, 0.33643] | 1.9274e-19 / 1.5419e-18 |
| Fit with all tokens offered | 0.11149 ± 0.01917 | — | — | — | — |

## Relative to native full distribution · Fraction of token pairs changing order

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Fitted scores restricted to three offered tokens | 0.33379 ± 0.024206 | Fit with all tokens offered | 0.16081 ± 0.024014 | [0.14801, 0.1736] | 4.419e-14 / 1.7676e-13 |
| Fit with all tokens offered | 0.17298 ± 0.03199 | — | — | — | — |

## Relative to native full distribution · Fraction of complete-output pairs changing order

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Fitted scores restricted to three offered tokens | 0.40434 ± 0.01571 | Fit with all tokens offered | 0.21845 ± 0.034686 | [0.19997, 0.23693] | 1.0888e-13 / 3.2663e-13 |
| Fit with all tokens offered | 0.18589 ± 0.03461 | — | — | — | — |

## Relative to native full distribution · Absolute change in distance between synonymous prompts’ output laws

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Fitted scores restricted to three offered tokens | 0.3697 ± 0.055778 | Fit with all tokens offered | 0.34082 ± 0.064511 | [0.30644, 0.37519] | 1.4186e-12 / 2.8372e-12 |
| Fit with all tokens offered | 0.028878 ± 0.017344 | — | — | — | — |

## Training mean squared error against each method’s own centered log targets

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Fitted scores restricted to three offered tokens | 0.085042 ± 0.0071327 | — | — | — | — |
| Fit with all tokens offered | 0.085042 ± 0.0071327 | — | — | — | — |

## Mean original probability outside the offered menu

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Fitted scores restricted to three offered tokens | 0.2479 ± 0.0066886 | — | — | — | — |

## Token probability error after conditioning both models on the same menu

| Method | Mean ± spread | Reference | Change ± spread | 95% interval | Raw / adjusted p |
|---|---:|---|---:|---:|---:|
| Fitted scores restricted to three offered tokens | 0.068705 ± 0.011081 | — | — | — | — |
