# Fixed language and agent comparisons

A token is one output symbol. Favorite-only assigns half a count per option plus one for the observed favorite. Pair scores use one plus observed pair wins. Native uses the model’s own log probabilities. VNM (von Neumann–Morgenstern) supplied utility for the agent uses expected correct-answer points less read cost given a best-informed final answer. Temperature divides scores before sampling. At zero choose a greatest score with the declared tie rule. Every row enumerates its complete named panel and possible answers, conditional on the recorded model. The language response is conditional on the four offered tokens. For tools, probability distance compares whole observed paths including correctness. Task points favor larger values. New-menu agreement scores the favorite with the original favorite removed. Transfer agreement reuses the first wording’s ordering on the second. [Rules and denominators](PROTOCOL.md#sampling-and-interventions) · [Full measurements](interventions.json)

## 32 letter prompts, 16 wording pairs

| Scores | Temperature | Probability distance from native | Points | Points minus native sampling at 1 | Points after removal | New-menu agreement | Wording transfer agreement | Transfer probability distance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Favorite only | 0 | 0.49555 | 0.25 | -0.0083166 | 0.25 | 0 | 1 | 0.38254 |
| Favorite only | 0.5 | 0.25057 | 0.25 | -0.0083166 | 0.25 | 0 | 1 | 0.1426 |
| Favorite only | 1 | 0.13592 | 0.25 | -0.0083166 | 0.25 | 0 | 1 | 0.15746 |
| Favorite only | 2 | 0.168 | 0.25 | -0.0083166 | 0.25 | 0 | 1 | 0.27005 |
| Pair wins | 0 | 0.49555 | 0.25 | -0.0083166 | 0.28125 | 1 | 1 | 0.38254 |
| Pair wins | 0.5 | 0.17374 | 0.25521 | -0.0031083 | 0.26116 | 1 | 1 | 0.16127 |
| Pair wins | 1 | 0.15468 | 0.25313 | -0.0051916 | 0.25521 | 1 | 1 | 0.2284 |
| Pair wins | 2 | 0.18526 | 0.25162 | -0.0067006 | 0.2524 | 1 | 1 | 0.30037 |
| Native | 0 | 0.49555 | 0.25 | -0.0083166 | 0.28125 | 1 | 1 | 0.38254 |
| Native | 0.5 | 0.19457 | 0.26282 | 0.0045014 | 0.26387 | 1 | 1 | 0.091878 |
| Native | 1 | 3.6754e-17 | 0.25832 | 0 | 0.25525 | 1 | 1 | 0.23533 |
| Native | 2 | 0.13275 | 0.25441 | -0.0039036 | 0.25227 | 1 | 1 | 0.30855 |

## 16 color-word prompts, eight wording pairs

| Scores | Temperature | Probability distance from native | Points | Points minus native sampling at 1 | Points after removal | New-menu agreement | Wording transfer agreement | Transfer probability distance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Favorite only | 0 | 0.42901 | 0.9375 | 0.37159 | 0 | 0.3125 | 0.875 | 0.40557 |
| Favorite only | 0.5 | 0.22175 | 0.70833 | 0.14243 | 0.020833 | 0.3125 | 0.875 | 0.21073 |
| Favorite only | 1 | 0.18486 | 0.47917 | -0.08674 | 0.020833 | 0.3125 | 0.875 | 0.21775 |
| Favorite only | 2 | 0.26397 | 0.35636 | -0.20955 | 0.020833 | 0.3125 | 0.875 | 0.28697 |
| Pair wins | 0 | 0.42901 | 0.9375 | 0.37159 | 0.0625 | 1 | 0.875 | 0.40557 |
| Pair wins | 0.5 | 0.13486 | 0.51875 | -0.047157 | 0.040179 | 1 | 0.875 | 0.20578 |
| Pair wins | 1 | 0.19707 | 0.39375 | -0.17216 | 0.03125 | 1 | 0.875 | 0.24938 |
| Pair wins | 2 | 0.26817 | 0.32268 | -0.24323 | 0.026109 | 1 | 0.875 | 0.29826 |
| Native | 0 | 0.42901 | 0.9375 | 0.37159 | 0.0625 | 1 | 0.875 | 0.40557 |
| Native | 0.5 | 0.18616 | 0.74406 | 0.17815 | 0.05955 | 1 | 0.875 | 0.25764 |
| Native | 1 | 4.4276e-17 | 0.56591 | 0 | 0.049284 | 1 | 0.875 | 0.22487 |
| Native | 2 | 0.16185 | 0.41631 | -0.14959 | 0.036926 | 1 | 0.875 | 0.24215 |

## Four requests, two wording pairs, four weighted hidden worlds

| Scores | Temperature | Probability distance from native | Points | Points minus native sampling at 1 | Points after removal | New-menu agreement | Wording transfer agreement | Transfer probability distance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 0 | 0.51176 | 0.825 | 0.11975 | 0.825 | 1 | 0 | 0.71429 |
| Native | 0.5 | 0.22218 | 0.80193 | 0.09668 | 0.75351 | 1 | 0 | 0.44402 |
| Native | 1 | 3.9031e-17 | 0.70525 | 0 | 0.63036 | 1 | 0 | 0.2437 |
| Native | 2 | 0.17706 | 0.59078 | -0.11447 | 0.52396 | 1 | 0 | 0.20771 |
| Favorite only | 0 | 0.51176 | 0.825 | 0.11975 | 0.375 | 0.25 | 0 | 0.71429 |
| Favorite only | 0.5 | 0.2535 | 0.71667 | 0.011415 | 0.54167 | 0.25 | 0 | 0.47619 |
| Favorite only | 1 | 0.18113 | 0.59583 | -0.10942 | 0.49167 | 0.25 | 0 | 0.33333 |
| Favorite only | 2 | 0.29218 | 0.52217 | -0.18308 | 0.45299 | 0.25 | 0 | 0.28868 |
| Pair wins | 0 | 0.51176 | 0.825 | 0.11975 | 0.825 | 1 | 0 | 0.71429 |
| Pair wins | 0.5 | 0.077675 | 0.68583 | -0.019419 | 0.64107 | 1 | 0 | 0.24762 |
| Pair wins | 1 | 0.18347 | 0.5825 | -0.12275 | 0.53194 | 1 | 0 | 0.2 |
| Pair wins | 2 | 0.28242 | 0.51777 | -0.18748 | 0.46948 | 1 | 0 | 0.21819 |
| VNM supplied utility, best-informed final answer | 0 | 0.63319 | 0.9 | 0.19475 | 0.825 | 1 | 0 | 0.71429 |
| VNM supplied utility, best-informed final answer | 0.5 | 0.18815 | 0.65546 | -0.049792 | 0.59814 | 1 | 0 | 0.21723 |
| VNM supplied utility, best-informed final answer | 1 | 0.26039 | 0.55868 | -0.14657 | 0.50616 | 1 | 0 | 0.22776 |
| VNM supplied utility, best-informed final answer | 2 | 0.32506 | 0.50367 | -0.20159 | 0.45609 | 1 | 0 | 0.24004 |
