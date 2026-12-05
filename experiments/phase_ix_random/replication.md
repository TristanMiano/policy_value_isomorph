# Initial confirmation and independent replication

Ordinary winning pays +1 for a win, zero for a draw and −1 for a loss. Each teaching reward trained an original player. We ranked teachers by the mean prize that their students earned on 44 later goals. The historical rank uses the earlier set of teachers on identical groups. The fixed random rank compares winning with 15 randomly assigned ending rewards and 16 that also pay during the game, held constant across groups. Its 95% range jointly resamples complete groups 10,000 times. A separate set of 31 random competitors was drawn in every group. The fraction outscored measures winning’s position among these in individual runs.

The initial study used groups 100–147. The replication uses independent boards, trained networks, opponents, and fresh reward draws from groups 148–371. The fixed comparison set is shared. The combined rows include both studies. For each newly drawn random family, the table gives winning’s advantage in mean student prize ± the group standard deviation, an individual paired 95% interval, and the p-value adjusted for the six planned contrasts within that stage. [Initial allocation](allocation.json) · [Replication allocation](replication.json)

| Game | Study | Groups | Historical rank / 32 | Fixed random rank / 32 [95% range] | Redrawn teachers outscored (%) ± spread [95% interval] | Winning minus ending-only teachers | Winning minus running teachers |
|---|---|---|---|---|---|---|---|
| Tic-tac-toe | initial | 48 | 1 | 1 [1, 1] | 76.1 ± 24.4 [69.1, 83.2] | 0.00492 ± 0.00511 [0.00344, 0.00641], p = 1.25e-07 | 0.00478 ± 0.00446 [0.00348, 0.00607], p = 1.13e-08 |
| Tic-tac-toe | replication | 224 | 1 | 1 [1, 1] | 77.6 ± 23.8 [74.4, 80.7] | 0.00492 ± 0.00500 [0.00426, 0.00558], p = 4.7e-34 | 0.00518 ± 0.00501 [0.00452, 0.00584], p = 2.07e-36 |
| Tic-tac-toe | pooled | 272 | 1 | 1 [1, 1] | 77.3 ± 23.9 [74.5, 80.2] | 0.00492 ± 0.00501 [0.00432, 0.00552], p = 4.73e-41 | 0.00511 ± 0.00491 [0.00452, 0.00570], p = 2.14e-44 |
| Connect Four | initial | 48 | 4 | 1 [1, 4] | 64.0 ± 29.0 [55.5, 72.4] | 0.00218 ± 0.00515 [0.00068, 0.00367], p = 0.0155 | 0.00305 ± 0.00533 [0.00150, 0.00460], p = 0.001 |
| Connect Four | replication | 224 | 2 | 1 [1, 1] | 66.7 ± 27.7 [63.1, 70.4] | 0.00297 ± 0.00526 [0.00228, 0.00367], p = 1.14e-14 | 0.00362 ± 0.00526 [0.00293, 0.00431], p = 5.16e-20 |
| Connect Four | pooled | 272 | 2 | 1 [1, 1] | 66.2 ± 27.9 [62.9, 69.6] | 0.00283 ± 0.00524 [0.00221, 0.00346], p = 2.32e-16 | 0.00352 ± 0.00527 [0.00289, 0.00415], p = 5.48e-23 |
| 4×4 Reversi | initial | 48 | 8 | 1 [1, 14] | 58.6 ± 25.1 [51.3, 65.9] | 0.00219 ± 0.00612 [0.00041, 0.00397], p = 0.0337 | 0.00196 ± 0.00590 [0.00024, 0.00367], p = 0.0337 |
| 4×4 Reversi | replication | 224 | 19 | 2 [1, 14] | 54.2 ± 29.0 [50.4, 58.0] | 0.00072 ± 0.00682 [-0.00018, 0.00162], p = 0.115 | 0.00104 ± 0.00676 [0.00015, 0.00193], p = 0.044 |
| 4×4 Reversi | pooled | 272 | 18 | 1 [1, 8] | 55.0 ± 28.3 [51.6, 58.4] | 0.00098 ± 0.00671 [0.00018, 0.00178], p = 0.0166 | 0.00120 ± 0.00661 [0.00041, 0.00199], p = 0.00592 |

[Raw and adjusted p-values](stage_mean_differences.tsv) · [Every fixed-panel rank by study and later goals](stage_ranks.tsv) · [Within-run placements by study](stage_percent_outscored.tsv)
