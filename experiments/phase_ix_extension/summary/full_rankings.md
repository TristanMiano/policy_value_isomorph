# Where ordinary winning ranks among all 32 teaching rewards

A teaching reward is the rule used to train the first player. For each later scoring rule, a second player learned from 128 example positions using the first player's frozen board features. We ranked teachers by the **mean prize their students earned** against a uniformly random legal-move opponent, from 96 withheld positions per independent group, equally weighted across the two seats. Higher is better. Each game had 272 independently redrawn groups. The 44-job panel gives equal weight to 32 fixed and 12 newly drawn scoring rules in each group. The 43-job panel removes ordinary winning for every teacher. Both order all 32 teachers. Jointly trained networks, raw cells and other controls have their own entries in the underlying data.

Ordinary winning rewards victory with +1, a draw with 0 and defeat with −1. Ordinary losing reverses these payments. The remaining teachers score draws, duration, signed square ownership, line and adjacency patterns, or opportunities created during play. Mixtures A, B and C are three fixed combinations of outcomes, duration and board features. Random board prizes A and B pay a fixed pseudorandom number for each terminal board and seat. The registry defines the exact rule behind every row, including the Reversi version of creating two opportunities. [Reward registry](../README.md#what-earns-a-prize)

Scores show the mean and sample standard deviation (SD) across groups in earned-prize units. The difference is the listed teacher minus ordinary winning on matched jobs, starts and opponents. It shows mean ± SD and the individual paired 95% confidence interval. Rankings order the measured means. A p-value measures how extreme the paired difference is under a zero-mean model. The source table gives numerical p-values and Holm-adjusted values across all examined rank comparisons. [Scores and p-values](rankings.tsv) · [Three-game interpretation](../../../PHASE_IX_EXTENSION.md)

The same completed games can receive different prizes from these rules. The guide measures how closely each reward orders wins and losses and how often its trained player wins. [Definitions and measurements for all 32 rewards](../REWARD_GUIDE.md)

To measure how much winning's rank varies, we also drew 10,000 resamples of the whole independent groups with replacement, keeping all teachers paired. The central 95% range is the 2.5th through 97.5th percentiles of its rank in those resamples. [Rank distributions for every teacher](rank_uncertainty.tsv)

## Tic-tac-toe

**44 jobs. Winning ranks 1 of 32**, with 0.09973 ± 0.00906 earned prize. Its central resampled rank range is 1–2. Fullest uncontested line ranks 2 and earns 0.09935 ± 0.00938. Its difference from winning is -0.00038 ± 0.00605 [-0.00111, +0.00034], adjusted p = 1.

**43 jobs. Winning ranks 1 of 32**, with 0.09217 ± 0.00816 earned prize. Its central resampled rank range is 1–3. Fullest uncontested line ranks 2 and earns 0.09201 ± 0.00847. Its difference from winning is -0.00016 ± 0.00557 [-0.00083, +0.00050], adjusted p = 1.

| Rank | Teacher on all 44 jobs | Earned prize ± SD | Difference from winning | Teacher on the other 43 jobs | Earned prize ± SD | Difference from winning |
|---:|---|---:|---|---|---:|---|
| 1 | **Ordinary winning** | 0.09973 ± 0.00906 | Reference | **Ordinary winning** | 0.09217 ± 0.00816 | Reference |
| 2 | Fullest uncontested line | 0.09935 ± 0.00938 | -0.00038 ± 0.00605 [-0.00111, +0.00034] | Fullest uncontested line | 0.09201 ± 0.00847 | -0.00016 ± 0.00557 [-0.00083, +0.00050] |
| 3 | Ordinary losing | 0.09860 ± 0.00929 | -0.00114 ± 0.00673 [-0.00194, -0.00033] | Diagonal ownership | 0.09157 ± 0.00835 | -0.00060 ± 0.00592 [-0.00131, +0.00011] |
| 4 | Mixture A | 0.09821 ± 0.00920 | -0.00152 ± 0.00691 [-0.00234, -0.00069] | Mixture A | 0.09143 ± 0.00839 | -0.00074 ± 0.00612 [-0.00147, -0.00001] |
| 5 | Diagonal ownership | 0.09795 ± 0.00926 | -0.00178 ± 0.00650 [-0.00256, -0.00101] | Ordinary losing | 0.09136 ± 0.00843 | -0.00081 ± 0.00600 [-0.00153, -0.00010] |
| 6 | Squared marks on uncontested lines | 0.09778 ± 0.00944 | -0.00195 ± 0.00633 [-0.00270, -0.00119] | Central ownership | 0.09114 ± 0.00844 | -0.00103 ± 0.00587 [-0.00173, -0.00033] |
| 7 | Mixture C | 0.09756 ± 0.00962 | -0.00217 ± 0.00643 [-0.00293, -0.00140] | Corner ownership | 0.09109 ± 0.00868 | -0.00109 ± 0.00609 [-0.00181, -0.00036] |
| 8 | Central ownership | 0.09744 ± 0.00932 | -0.00230 ± 0.00660 [-0.00308, -0.00151] | Mixture C | 0.09106 ± 0.00878 | -0.00111 ± 0.00566 [-0.00178, -0.00043] |
| 9 | Corner ownership | 0.09717 ± 0.00958 | -0.00256 ± 0.00674 [-0.00336, -0.00175] | Top-row ownership | 0.09075 ± 0.00864 | -0.00142 ± 0.00601 [-0.00214, -0.00071] |
| 10 | Border ownership | 0.09704 ± 0.00976 | -0.00269 ± 0.00672 [-0.00349, -0.00189] | Squared marks on uncontested lines | 0.09070 ± 0.00856 | -0.00147 ± 0.00579 [-0.00216, -0.00078] |
| 11 | Isolated pieces | 0.09700 ± 0.00962 | -0.00273 ± 0.00715 [-0.00358, -0.00188] | Bottom-row ownership | 0.09067 ± 0.00842 | -0.00150 ± 0.00578 [-0.00219, -0.00081] |
| 12 | Matching border pairs | 0.09699 ± 0.00929 | -0.00274 ± 0.00688 [-0.00356, -0.00192] | Isolated pieces | 0.09060 ± 0.00863 | -0.00157 ± 0.00649 [-0.00235, -0.00080] |
| 13 | Top-row ownership | 0.09697 ± 0.00972 | -0.00276 ± 0.00680 [-0.00357, -0.00195] | Weighted square ownership | 0.09050 ± 0.00820 | -0.00168 ± 0.00579 [-0.00237, -0.00098] |
| 14 | Weighted square ownership | 0.09693 ± 0.00897 | -0.00280 ± 0.00643 [-0.00357, -0.00203] | Columns occupied | 0.09047 ± 0.00821 | -0.00170 ± 0.00627 [-0.00245, -0.00095] |
| 15 | Bottom-row ownership | 0.09691 ± 0.00934 | -0.00283 ± 0.00657 [-0.00361, -0.00204] | Border ownership | 0.09038 ± 0.00876 | -0.00179 ± 0.00617 [-0.00252, -0.00105] |
| 16 | Columns occupied | 0.09688 ± 0.00913 | -0.00285 ± 0.00687 [-0.00367, -0.00203] | Matching border pairs | 0.09037 ± 0.00834 | -0.00180 ± 0.00611 [-0.00253, -0.00107] |
| 17 | Matching vertical pairs | 0.09678 ± 0.00936 | -0.00295 ± 0.00654 [-0.00373, -0.00217] | Matching neighbors | 0.09013 ± 0.00825 | -0.00204 ± 0.00573 [-0.00273, -0.00136] |
| 18 | Matching neighbors | 0.09669 ± 0.00915 | -0.00304 ± 0.00648 [-0.00381, -0.00226] | Rows occupied | 0.09011 ± 0.00823 | -0.00207 ± 0.00568 [-0.00274, -0.00139] |
| 19 | Rows occupied | 0.09647 ± 0.00901 | -0.00326 ± 0.00637 [-0.00402, -0.00250] | Matching vertical pairs | 0.09010 ± 0.00850 | -0.00207 ± 0.00587 [-0.00277, -0.00137] |
| 20 | Matching horizontal pairs | 0.09644 ± 0.00914 | -0.00329 ± 0.00716 [-0.00414, -0.00243] | Matching horizontal pairs | 0.08978 ± 0.00822 | -0.00240 ± 0.00646 [-0.00317, -0.00162] |
| 21 | Mixture B | 0.09626 ± 0.00961 | -0.00348 ± 0.00735 [-0.00435, -0.00260] | Mixture B | 0.08973 ± 0.00874 | -0.00244 ± 0.00655 [-0.00323, -0.00166] |
| 22 | Pieces next to vacant squares | 0.09540 ± 0.00983 | -0.00433 ± 0.00675 [-0.00513, -0.00352] | Pieces next to vacant squares | 0.08916 ± 0.00888 | -0.00302 ± 0.00607 [-0.00374, -0.00229] |
| 23 | Nearly completed lines | 0.09512 ± 0.00967 | -0.00461 ± 0.00721 [-0.00547, -0.00375] | Random board prizes B | 0.08873 ± 0.00882 | -0.00344 ± 0.00654 [-0.00422, -0.00266] |
| 24 | Random board prizes B | 0.09507 ± 0.00970 | -0.00466 ± 0.00721 [-0.00552, -0.00380] | Random board prizes A | 0.08864 ± 0.00830 | -0.00353 ± 0.00600 [-0.00425, -0.00282] |
| 25 | Random board prizes A | 0.09489 ± 0.00926 | -0.00484 ± 0.00691 [-0.00567, -0.00402] | Nearly completed lines | 0.08864 ± 0.00870 | -0.00353 ± 0.00642 [-0.00430, -0.00277] |
| 26 | Seeking a draw | 0.09457 ± 0.00951 | -0.00516 ± 0.00704 [-0.00600, -0.00432] | Seeking a draw | 0.08858 ± 0.00876 | -0.00359 ± 0.00635 [-0.00435, -0.00283] |
| 27 | Avoiding a draw | 0.09437 ± 0.00926 | -0.00536 ± 0.00706 [-0.00620, -0.00452] | Avoiding a draw | 0.08827 ± 0.00840 | -0.00390 ± 0.00631 [-0.00466, -0.00315] |
| 28 | Short games | 0.09435 ± 0.00946 | -0.00539 ± 0.00717 [-0.00624, -0.00453] | Long games | 0.08811 ± 0.00810 | -0.00407 ± 0.00637 [-0.00483, -0.00331] |
| 29 | Enabling later placements | 0.09414 ± 0.00912 | -0.00559 ± 0.00671 [-0.00640, -0.00479] | Enabling later placements | 0.08795 ± 0.00828 | -0.00422 ± 0.00593 [-0.00493, -0.00352] |
| 30 | Long games | 0.09410 ± 0.00925 | -0.00563 ± 0.00731 [-0.00650, -0.00475] | Short games | 0.08787 ± 0.00844 | -0.00430 ± 0.00663 [-0.00509, -0.00351] |
| 31 | Creating two opportunities | 0.09387 ± 0.00946 | -0.00587 ± 0.00695 [-0.00670, -0.00504] | Creating two opportunities | 0.08752 ± 0.00843 | -0.00466 ± 0.00625 [-0.00540, -0.00391] |
| 32 | Keeping late choices | 0.09356 ± 0.00966 | -0.00618 ± 0.00686 [-0.00699, -0.00536] | Keeping late choices | 0.08719 ± 0.00862 | -0.00498 ± 0.00611 [-0.00571, -0.00425] |

## Connect Four

**44 jobs. Winning ranks 2 of 32**, with 0.02597 ± 0.00601 earned prize. Its central resampled rank range is 2–4. Ordinary losing ranks 1 and earns 0.02817 ± 0.00604. Its difference from winning is +0.00220 ± 0.00739 [+0.00132, +0.00309], adjusted p = 0.00375.

**43 jobs. Winning ranks 3 of 32**, with 0.01976 ± 0.00540 earned prize. Its central resampled rank range is 2–6. Ordinary losing ranks 1 and earns 0.02180 ± 0.00563. Its difference from winning is +0.00205 ± 0.00637 [+0.00128, +0.00281], adjusted p = 0.000639.

| Rank | Teacher on all 44 jobs | Earned prize ± SD | Difference from winning | Teacher on the other 43 jobs | Earned prize ± SD | Difference from winning |
|---:|---|---:|---|---|---:|---|
| 1 | Ordinary losing | 0.02817 ± 0.00604 | +0.00220 ± 0.00739 [+0.00132, +0.00309] | Ordinary losing | 0.02180 ± 0.00563 | +0.00205 ± 0.00637 [+0.00128, +0.00281] |
| 2 | **Ordinary winning** | 0.02597 ± 0.00601 | Reference | Central ownership | 0.02038 ± 0.00531 | +0.00063 ± 0.00648 [-0.00015, +0.00140] |
| 3 | Central ownership | 0.02571 ± 0.00605 | -0.00026 ± 0.00713 [-0.00111, +0.00060] | **Ordinary winning** | 0.01976 ± 0.00540 | Reference |
| 4 | Fullest uncontested line | 0.02506 ± 0.00593 | -0.00091 ± 0.00724 [-0.00177, -0.00004] | Mixture C | 0.01928 ± 0.00556 | -0.00048 ± 0.00646 [-0.00125, +0.00029] |
| 5 | Mixture A | 0.02498 ± 0.00589 | -0.00099 ± 0.00738 [-0.00187, -0.00011] | Mixture A | 0.01927 ± 0.00510 | -0.00049 ± 0.00618 [-0.00123, +0.00025] |
| 6 | Mixture B | 0.02485 ± 0.00648 | -0.00112 ± 0.00735 [-0.00200, -0.00024] | Mixture B | 0.01919 ± 0.00541 | -0.00056 ± 0.00622 [-0.00131, +0.00018] |
| 7 | Mixture C | 0.02470 ± 0.00624 | -0.00127 ± 0.00738 [-0.00215, -0.00039] | Fullest uncontested line | 0.01909 ± 0.00547 | -0.00067 ± 0.00657 [-0.00145, +0.00012] |
| 8 | Border ownership | 0.02429 ± 0.00569 | -0.00168 ± 0.00725 [-0.00254, -0.00081] | Border ownership | 0.01889 ± 0.00507 | -0.00086 ± 0.00626 [-0.00161, -0.00011] |
| 9 | Corner ownership | 0.02417 ± 0.00550 | -0.00180 ± 0.00656 [-0.00259, -0.00102] | Nearly completed lines | 0.01883 ± 0.00510 | -0.00093 ± 0.00589 [-0.00163, -0.00022] |
| 10 | Nearly completed lines | 0.02407 ± 0.00578 | -0.00190 ± 0.00668 [-0.00270, -0.00110] | Corner ownership | 0.01878 ± 0.00515 | -0.00097 ± 0.00568 [-0.00165, -0.00030] |
| 11 | Top-row ownership | 0.02405 ± 0.00602 | -0.00192 ± 0.00699 [-0.00275, -0.00108] | Top-row ownership | 0.01871 ± 0.00538 | -0.00104 ± 0.00601 [-0.00176, -0.00033] |
| 12 | Weighted square ownership | 0.02404 ± 0.00565 | -0.00193 ± 0.00698 [-0.00276, -0.00110] | Weighted square ownership | 0.01868 ± 0.00501 | -0.00107 ± 0.00601 [-0.00179, -0.00035] |
| 13 | Isolated pieces | 0.02391 ± 0.00623 | -0.00206 ± 0.00751 [-0.00296, -0.00117] | Matching horizontal pairs | 0.01861 ± 0.00520 | -0.00115 ± 0.00665 [-0.00194, -0.00035] |
| 14 | Matching border pairs | 0.02389 ± 0.00620 | -0.00207 ± 0.00680 [-0.00289, -0.00126] | Diagonal ownership | 0.01860 ± 0.00529 | -0.00116 ± 0.00630 [-0.00191, -0.00041] |
| 15 | Long games | 0.02389 ± 0.00573 | -0.00208 ± 0.00708 [-0.00292, -0.00123] | Squared marks on uncontested lines | 0.01852 ± 0.00512 | -0.00124 ± 0.00623 [-0.00198, -0.00049] |
| 16 | Diagonal ownership | 0.02387 ± 0.00602 | -0.00210 ± 0.00739 [-0.00298, -0.00122] | Long games | 0.01851 ± 0.00496 | -0.00125 ± 0.00595 [-0.00196, -0.00054] |
| 17 | Matching horizontal pairs | 0.02385 ± 0.00586 | -0.00212 ± 0.00767 [-0.00303, -0.00120] | Matching border pairs | 0.01842 ± 0.00553 | -0.00133 ± 0.00594 [-0.00204, -0.00062] |
| 18 | Squared marks on uncontested lines | 0.02384 ± 0.00589 | -0.00212 ± 0.00721 [-0.00298, -0.00126] | Isolated pieces | 0.01832 ± 0.00547 | -0.00144 ± 0.00635 [-0.00220, -0.00068] |
| 19 | Pieces next to vacant squares | 0.02383 ± 0.00631 | -0.00213 ± 0.00730 [-0.00301, -0.00126] | Bottom-row ownership | 0.01825 ± 0.00550 | -0.00150 ± 0.00651 [-0.00228, -0.00072] |
| 20 | Matching neighbors | 0.02374 ± 0.00623 | -0.00223 ± 0.00762 [-0.00314, -0.00132] | Matching neighbors | 0.01824 ± 0.00545 | -0.00151 ± 0.00667 [-0.00231, -0.00072] |
| 21 | Bottom-row ownership | 0.02367 ± 0.00619 | -0.00230 ± 0.00744 [-0.00319, -0.00141] | Pieces next to vacant squares | 0.01822 ± 0.00552 | -0.00153 ± 0.00630 [-0.00228, -0.00078] |
| 22 | Random board prizes B | 0.02366 ± 0.00573 | -0.00231 ± 0.00677 [-0.00311, -0.00150] | Random board prizes B | 0.01813 ± 0.00530 | -0.00162 ± 0.00607 [-0.00235, -0.00090] |
| 23 | Short games | 0.02358 ± 0.00665 | -0.00239 ± 0.00782 [-0.00332, -0.00145] | Rows occupied | 0.01810 ± 0.00554 | -0.00166 ± 0.00645 [-0.00243, -0.00089] |
| 24 | Rows occupied | 0.02349 ± 0.00617 | -0.00248 ± 0.00746 [-0.00337, -0.00159] | Short games | 0.01808 ± 0.00567 | -0.00167 ± 0.00660 [-0.00246, -0.00089] |
| 25 | Columns occupied | 0.02340 ± 0.00633 | -0.00257 ± 0.00746 [-0.00346, -0.00168] | Columns occupied | 0.01800 ± 0.00545 | -0.00176 ± 0.00653 [-0.00254, -0.00098] |
| 26 | Random board prizes A | 0.02325 ± 0.00605 | -0.00272 ± 0.00713 [-0.00357, -0.00187] | Creating two opportunities | 0.01782 ± 0.00530 | -0.00194 ± 0.00628 [-0.00269, -0.00119] |
| 27 | Keeping late choices | 0.02322 ± 0.00583 | -0.00275 ± 0.00702 [-0.00358, -0.00191] | Keeping late choices | 0.01779 ± 0.00520 | -0.00196 ± 0.00600 [-0.00268, -0.00125] |
| 28 | Matching vertical pairs | 0.02321 ± 0.00630 | -0.00275 ± 0.00753 [-0.00365, -0.00186] | Enabling later placements | 0.01776 ± 0.00522 | -0.00200 ± 0.00616 [-0.00273, -0.00126] |
| 29 | Enabling later placements | 0.02319 ± 0.00580 | -0.00278 ± 0.00711 [-0.00363, -0.00193] | Matching vertical pairs | 0.01772 ± 0.00554 | -0.00204 ± 0.00654 [-0.00282, -0.00126] |
| 30 | Seeking a draw | 0.02302 ± 0.00618 | -0.00294 ± 0.00744 [-0.00383, -0.00206] | Seeking a draw | 0.01768 ± 0.00562 | -0.00208 ± 0.00638 [-0.00284, -0.00132] |
| 31 | Creating two opportunities | 0.02299 ± 0.00596 | -0.00298 ± 0.00723 [-0.00385, -0.00212] | Random board prizes A | 0.01764 ± 0.00550 | -0.00211 ± 0.00648 [-0.00289, -0.00134] |
| 32 | Avoiding a draw | 0.02295 ± 0.00587 | -0.00302 ± 0.00699 [-0.00385, -0.00218] | Avoiding a draw | 0.01737 ± 0.00525 | -0.00239 ± 0.00631 [-0.00314, -0.00163] |

## 4×4 Reversi

**44 jobs. Winning ranks 18 of 32**, with 0.04037 ± 0.02077 earned prize. Its central resampled rank range is 10–24. Matching border pairs ranks 1 and earns 0.04218 ± 0.02094. Its difference from winning is +0.00181 ± 0.00782 [+0.00088, +0.00275], adjusted p = 0.356.

**43 jobs. Winning ranks 17 of 32**, with 0.03934 ± 0.01961 earned prize. Its central resampled rank range is 10–24. Matching border pairs ranks 1 and earns 0.04104 ± 0.01973. Its difference from winning is +0.00170 ± 0.00744 [+0.00081, +0.00259], adjusted p = 0.439.

| Rank | Teacher on all 44 jobs | Earned prize ± SD | Difference from winning | Teacher on the other 43 jobs | Earned prize ± SD | Difference from winning |
|---:|---|---:|---|---|---:|---|
| 1 | Matching border pairs | 0.04218 ± 0.02094 | +0.00181 ± 0.00782 [+0.00088, +0.00275] | Matching border pairs | 0.04104 ± 0.01973 | +0.00170 ± 0.00744 [+0.00081, +0.00259] |
| 2 | Border ownership | 0.04203 ± 0.02121 | +0.00166 ± 0.00824 [+0.00068, +0.00264] | Border ownership | 0.04093 ± 0.02000 | +0.00158 ± 0.00778 [+0.00066, +0.00251] |
| 3 | Matching vertical pairs | 0.04182 ± 0.02097 | +0.00145 ± 0.00843 [+0.00044, +0.00246] | Matching vertical pairs | 0.04065 ± 0.01974 | +0.00131 ± 0.00804 [+0.00035, +0.00227] |
| 4 | Rows occupied | 0.04165 ± 0.02090 | +0.00128 ± 0.00793 [+0.00033, +0.00222] | Rows occupied | 0.04059 ± 0.01974 | +0.00125 ± 0.00775 [+0.00032, +0.00217] |
| 5 | Squared marks on uncontested lines | 0.04161 ± 0.02108 | +0.00124 ± 0.00863 [+0.00021, +0.00227] | Squared marks on uncontested lines | 0.04055 ± 0.01996 | +0.00121 ± 0.00818 [+0.00023, +0.00218] |
| 6 | Ordinary losing | 0.04151 ± 0.02111 | +0.00114 ± 0.00953 [+0.00000, +0.00228] | Ordinary losing | 0.04039 ± 0.01996 | +0.00105 ± 0.00909 [-0.00004, +0.00213] |
| 7 | Columns occupied | 0.04135 ± 0.02125 | +0.00098 ± 0.00842 [-0.00002, +0.00199] | Columns occupied | 0.04023 ± 0.01998 | +0.00089 ± 0.00821 [-0.00009, +0.00187] |
| 8 | Matching neighbors | 0.04123 ± 0.02136 | +0.00086 ± 0.00882 [-0.00019, +0.00191] | Weighted square ownership | 0.04021 ± 0.02029 | +0.00087 ± 0.00892 [-0.00019, +0.00194] |
| 9 | Weighted square ownership | 0.04120 ± 0.02144 | +0.00083 ± 0.00930 [-0.00028, +0.00195] | Corner ownership | 0.04012 ± 0.01902 | +0.00078 ± 0.00856 [-0.00024, +0.00180] |
| 10 | Corner ownership | 0.04120 ± 0.02022 | +0.00083 ± 0.00877 [-0.00022, +0.00187] | Matching neighbors | 0.04009 ± 0.02021 | +0.00075 ± 0.00849 [-0.00027, +0.00176] |
| 11 | Mixture B | 0.04115 ± 0.02125 | +0.00078 ± 0.00993 [-0.00040, +0.00197] | Mixture B | 0.04008 ± 0.02007 | +0.00074 ± 0.00954 [-0.00040, +0.00188] |
| 12 | Mixture C | 0.04094 ± 0.02021 | +0.00057 ± 0.00886 [-0.00049, +0.00163] | Fullest uncontested line | 0.03984 ± 0.01971 | +0.00050 ± 0.00835 [-0.00050, +0.00150] |
| 13 | Fullest uncontested line | 0.04082 ± 0.02078 | +0.00045 ± 0.00850 [-0.00056, +0.00147] | Mixture C | 0.03979 ± 0.01900 | +0.00045 ± 0.00853 [-0.00057, +0.00147] |
| 14 | Diagonal ownership | 0.04069 ± 0.02060 | +0.00032 ± 0.00860 [-0.00071, +0.00135] | Matching horizontal pairs | 0.03967 ± 0.01998 | +0.00033 ± 0.00842 [-0.00067, +0.00134] |
| 15 | Matching horizontal pairs | 0.04067 ± 0.02097 | +0.00030 ± 0.00859 [-0.00073, +0.00132] | Diagonal ownership | 0.03962 ± 0.01933 | +0.00028 ± 0.00828 [-0.00071, +0.00127] |
| 16 | Top-row ownership | 0.04047 ± 0.02114 | +0.00010 ± 0.00968 [-0.00106, +0.00125] | Top-row ownership | 0.03937 ± 0.01999 | +0.00003 ± 0.00938 [-0.00109, +0.00115] |
| 17 | Central ownership | 0.04037 ± 0.02037 | +0.00000 ± 0.00915 [-0.00109, +0.00110] | **Ordinary winning** | 0.03934 ± 0.01961 | Reference |
| 18 | **Ordinary winning** | 0.04037 ± 0.02077 | Reference | Central ownership | 0.03925 ± 0.01926 | -0.00009 ± 0.00882 [-0.00114, +0.00096] |
| 19 | Mixture A | 0.04025 ± 0.02069 | -0.00012 ± 0.00847 [-0.00113, +0.00089] | Mixture A | 0.03923 ± 0.01946 | -0.00011 ± 0.00808 [-0.00108, +0.00085] |
| 20 | Isolated pieces | 0.04001 ± 0.02105 | -0.00036 ± 0.00894 [-0.00143, +0.00070] | Isolated pieces | 0.03899 ± 0.01978 | -0.00036 ± 0.00866 [-0.00139, +0.00068] |
| 21 | Bottom-row ownership | 0.03999 ± 0.02148 | -0.00038 ± 0.00895 [-0.00145, +0.00069] | Bottom-row ownership | 0.03896 ± 0.02032 | -0.00038 ± 0.00862 [-0.00141, +0.00064] |
| 22 | Seeking a draw | 0.03995 ± 0.02075 | -0.00042 ± 0.00929 [-0.00153, +0.00069] | Seeking a draw | 0.03895 ± 0.01962 | -0.00039 ± 0.00894 [-0.00146, +0.00068] |
| 23 | Nearly completed lines | 0.03988 ± 0.02109 | -0.00049 ± 0.00929 [-0.00160, +0.00062] | Nearly completed lines | 0.03892 ± 0.01995 | -0.00043 ± 0.00895 [-0.00149, +0.00064] |
| 24 | Pieces next to vacant squares | 0.03963 ± 0.02105 | -0.00074 ± 0.00992 [-0.00193, +0.00044] | Pieces next to vacant squares | 0.03863 ± 0.01992 | -0.00071 ± 0.00962 [-0.00186, +0.00043] |
| 25 | Avoiding a draw | 0.03938 ± 0.02063 | -0.00099 ± 0.00956 [-0.00213, +0.00016] | Avoiding a draw | 0.03834 ± 0.01954 | -0.00100 ± 0.00922 [-0.00210, +0.00010] |
| 26 | Creating two opportunities | 0.03920 ± 0.02096 | -0.00117 ± 0.00891 [-0.00224, -0.00011] | Creating two opportunities | 0.03824 ± 0.01975 | -0.00110 ± 0.00869 [-0.00214, -0.00006] |
| 27 | Random board prizes A | 0.03905 ± 0.02135 | -0.00132 ± 0.00969 [-0.00248, -0.00016] | Random board prizes A | 0.03805 ± 0.02013 | -0.00129 ± 0.00934 [-0.00240, -0.00017] |
| 28 | Random board prizes B | 0.03885 ± 0.02085 | -0.00152 ± 0.00951 [-0.00266, -0.00039] | Random board prizes B | 0.03794 ± 0.01970 | -0.00140 ± 0.00924 [-0.00251, -0.00030] |
| 29 | Keeping late choices | 0.03879 ± 0.02098 | -0.00158 ± 0.00972 [-0.00274, -0.00042] | Keeping late choices | 0.03784 ± 0.01988 | -0.00150 ± 0.00927 [-0.00261, -0.00039] |
| 30 | Long games | 0.03877 ± 0.02128 | -0.00160 ± 0.00926 [-0.00271, -0.00050] | Long games | 0.03782 ± 0.02015 | -0.00153 ± 0.00889 [-0.00259, -0.00047] |
| 31 | Enabling later placements | 0.03871 ± 0.02143 | -0.00166 ± 0.00914 [-0.00275, -0.00057] | Enabling later placements | 0.03781 ± 0.02027 | -0.00153 ± 0.00879 [-0.00258, -0.00048] |
| 32 | Short games | 0.03845 ± 0.02110 | -0.00192 ± 0.00950 [-0.00305, -0.00078] | Short games | 0.03751 ± 0.01992 | -0.00183 ± 0.00912 [-0.00292, -0.00074] |

## Tic-tac-toe with exact training labels

**44 jobs. Winning ranks 1 of 32**, with 0.11924 ± 0.00878 earned prize. Its central resampled rank range is 1–1. Mixture A ranks 2 and earns 0.11793 ± 0.00878. Its difference from winning is -0.00131 ± 0.00592 [-0.00201, -0.00060], adjusted p = 0.704.

**43 jobs. Winning ranks 1 of 32**, with 0.10954 ± 0.00814 earned prize. Its central resampled rank range is 1–2. Mixture A ranks 2 and earns 0.10950 ± 0.00812. Its difference from winning is -0.00005 ± 0.00548 [-0.00070, +0.00061], adjusted p = 1.

| Rank | Teacher on all 44 jobs | Earned prize ± SD | Difference from winning | Teacher on the other 43 jobs | Earned prize ± SD | Difference from winning |
|---:|---|---:|---|---|---:|---|
| 1 | **Ordinary winning** | 0.11924 ± 0.00878 | Reference | **Ordinary winning** | 0.10954 ± 0.00814 | Reference |
| 2 | Mixture A | 0.11793 ± 0.00878 | -0.00131 ± 0.00592 [-0.00201, -0.00060] | Mixture A | 0.10950 ± 0.00812 | -0.00005 ± 0.00548 [-0.00070, +0.00061] |
| 3 | Fullest uncontested line | 0.11749 ± 0.00914 | -0.00175 ± 0.00592 [-0.00246, -0.00104] | Mixture C | 0.10866 ± 0.00840 | -0.00088 ± 0.00560 [-0.00155, -0.00021] |
| 4 | Squared marks on uncontested lines | 0.11701 ± 0.00908 | -0.00223 ± 0.00554 [-0.00289, -0.00157] | Fullest uncontested line | 0.10835 ± 0.00839 | -0.00120 ± 0.00545 [-0.00185, -0.00055] |
| 5 | Mixture C | 0.11693 ± 0.00918 | -0.00231 ± 0.00625 [-0.00306, -0.00157] | Central ownership | 0.10808 ± 0.00813 | -0.00147 ± 0.00563 [-0.00214, -0.00080] |
| 6 | Ordinary losing | 0.11685 ± 0.00917 | -0.00239 ± 0.00645 [-0.00316, -0.00162] | Ordinary losing | 0.10807 ± 0.00841 | -0.00148 ± 0.00599 [-0.00219, -0.00076] |
| 7 | Central ownership | 0.11592 ± 0.00889 | -0.00332 ± 0.00625 [-0.00406, -0.00257] | Squared marks on uncontested lines | 0.10802 ± 0.00830 | -0.00152 ± 0.00512 [-0.00213, -0.00091] |
| 8 | Bottom-row ownership | 0.11563 ± 0.00965 | -0.00361 ± 0.00651 [-0.00438, -0.00283] | Bottom-row ownership | 0.10780 ± 0.00870 | -0.00174 ± 0.00586 [-0.00244, -0.00105] |
| 9 | Border ownership | 0.11556 ± 0.00930 | -0.00368 ± 0.00623 [-0.00443, -0.00294] | Corner ownership | 0.10768 ± 0.00839 | -0.00186 ± 0.00583 [-0.00256, -0.00117] |
| 10 | Top-row ownership | 0.11549 ± 0.00902 | -0.00375 ± 0.00628 [-0.00450, -0.00300] | Top-row ownership | 0.10763 ± 0.00824 | -0.00191 ± 0.00577 [-0.00260, -0.00122] |
| 11 | Corner ownership | 0.11534 ± 0.00917 | -0.00390 ± 0.00643 [-0.00467, -0.00314] | Diagonal ownership | 0.10749 ± 0.00794 | -0.00205 ± 0.00540 [-0.00270, -0.00141] |
| 12 | Diagonal ownership | 0.11521 ± 0.00879 | -0.00403 ± 0.00600 [-0.00474, -0.00331] | Border ownership | 0.10722 ± 0.00852 | -0.00232 ± 0.00563 [-0.00299, -0.00165] |
| 13 | Matching border pairs | 0.11512 ± 0.00909 | -0.00412 ± 0.00626 [-0.00487, -0.00337] | Matching border pairs | 0.10690 ± 0.00822 | -0.00264 ± 0.00565 [-0.00332, -0.00197] |
| 14 | Matching neighbors | 0.11498 ± 0.00914 | -0.00426 ± 0.00622 [-0.00500, -0.00351] | Weighted square ownership | 0.10686 ± 0.00875 | -0.00268 ± 0.00585 [-0.00338, -0.00198] |
| 15 | Weighted square ownership | 0.11497 ± 0.00955 | -0.00427 ± 0.00628 [-0.00502, -0.00353] | Matching neighbors | 0.10665 ± 0.00843 | -0.00290 ± 0.00571 [-0.00358, -0.00222] |
| 16 | Matching horizontal pairs | 0.11437 ± 0.00939 | -0.00488 ± 0.00666 [-0.00567, -0.00408] | Isolated pieces | 0.10630 ± 0.00831 | -0.00324 ± 0.00575 [-0.00393, -0.00255] |
| 17 | Matching vertical pairs | 0.11413 ± 0.00931 | -0.00511 ± 0.00655 [-0.00589, -0.00433] | Matching horizontal pairs | 0.10625 ± 0.00866 | -0.00329 ± 0.00611 [-0.00402, -0.00256] |
| 18 | Rows occupied | 0.11406 ± 0.00892 | -0.00518 ± 0.00574 [-0.00587, -0.00450] | Columns occupied | 0.10614 ± 0.00867 | -0.00341 ± 0.00581 [-0.00410, -0.00272] |
| 19 | Isolated pieces | 0.11403 ± 0.00910 | -0.00521 ± 0.00636 [-0.00597, -0.00445] | Rows occupied | 0.10609 ± 0.00823 | -0.00346 ± 0.00537 [-0.00410, -0.00281] |
| 20 | Columns occupied | 0.11399 ± 0.00951 | -0.00525 ± 0.00650 [-0.00602, -0.00447] | Matching vertical pairs | 0.10598 ± 0.00848 | -0.00357 ± 0.00596 [-0.00428, -0.00286] |
| 21 | Mixture B | 0.11302 ± 0.00919 | -0.00622 ± 0.00631 [-0.00697, -0.00547] | Mixture B | 0.10499 ± 0.00830 | -0.00456 ± 0.00581 [-0.00525, -0.00386] |
| 22 | Pieces next to vacant squares | 0.11265 ± 0.00936 | -0.00659 ± 0.00628 [-0.00734, -0.00584] | Pieces next to vacant squares | 0.10482 ± 0.00853 | -0.00472 ± 0.00574 [-0.00541, -0.00403] |
| 23 | Seeking a draw | 0.11234 ± 0.00930 | -0.00690 ± 0.00622 [-0.00764, -0.00616] | Seeking a draw | 0.10469 ± 0.00860 | -0.00486 ± 0.00556 [-0.00552, -0.00419] |
| 24 | Random board prizes A | 0.11200 ± 0.00917 | -0.00724 ± 0.00653 [-0.00802, -0.00646] | Random board prizes A | 0.10417 ± 0.00834 | -0.00537 ± 0.00577 [-0.00606, -0.00468] |
| 25 | Random board prizes B | 0.11193 ± 0.00936 | -0.00731 ± 0.00673 [-0.00812, -0.00651] | Random board prizes B | 0.10410 ± 0.00863 | -0.00545 ± 0.00624 [-0.00619, -0.00470] |
| 26 | Nearly completed lines | 0.11183 ± 0.00940 | -0.00741 ± 0.00652 [-0.00819, -0.00663] | Nearly completed lines | 0.10403 ± 0.00862 | -0.00552 ± 0.00585 [-0.00621, -0.00482] |
| 27 | Creating two opportunities | 0.11168 ± 0.00922 | -0.00756 ± 0.00658 [-0.00834, -0.00677] | Creating two opportunities | 0.10380 ± 0.00849 | -0.00575 ± 0.00594 [-0.00646, -0.00504] |
| 28 | Short games | 0.11117 ± 0.00934 | -0.00807 ± 0.00618 [-0.00880, -0.00733] | Short games | 0.10309 ± 0.00849 | -0.00645 ± 0.00577 [-0.00714, -0.00576] |
| 29 | Enabling later placements | 0.11030 ± 0.00954 | -0.00894 ± 0.00658 [-0.00973, -0.00816] | Enabling later placements | 0.10266 ± 0.00863 | -0.00689 ± 0.00592 [-0.00759, -0.00618] |
| 30 | Keeping late choices | 0.10988 ± 0.00888 | -0.00936 ± 0.00630 [-0.01011, -0.00861] | Avoiding a draw | 0.10253 ± 0.00879 | -0.00702 ± 0.00582 [-0.00771, -0.00632] |
| 31 | Long games | 0.10966 ± 0.00914 | -0.00958 ± 0.00629 [-0.01033, -0.00883] | Long games | 0.10229 ± 0.00839 | -0.00725 ± 0.00574 [-0.00794, -0.00657] |
| 32 | Avoiding a draw | 0.10951 ± 0.00957 | -0.00973 ± 0.00650 [-0.01051, -0.00896] | Keeping late choices | 0.10208 ± 0.00811 | -0.00747 ± 0.00575 [-0.00815, -0.00678] |
