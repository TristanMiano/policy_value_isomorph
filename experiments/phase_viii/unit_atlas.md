# Reading one network at a time

These are exact readouts of the first confirmation original, first partition and first initialization. Displayed coefficients are rounded. A readout combines the nonnegative hidden activities h with the listed weights in unit order, then adds its bias. Correlation is signed and measured on withheld moves. Each unit's candidate explanation was selected on training moves. A correlation near zero or an unvarying unit provides little interpretation. The last column measures the percentage of decisions changed when that unit alone took the activation of another legal candidate board of the same seat at similar depth. Each replacement changes one candidate score while holding the other legal options fixed.

## tictactoe, Copying, board and move, 2 final units

Score = +1.0907 + (-0.3987, -0.6513) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | game ends | -0.853 | 86.5 | 27.1 |
| 1 | game ends | +0.624 | 73.9 | 5.2 |

The training-selected final unit is 0. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 11 | -0.8767 | opponent has an open near-complete line | -0.610 |
| 47 | -0.5022 | mover completes a line | +0.771 |
| 39 | -0.6090 | mover occupies cell 3 | +0.323 |

Changing those three paths changed 5.2% of the 192 decisions. Changing three randomly selected paths changed 3.1%.

## tictactoe, Copying, board and move, 8 final units

Score = +0.1683 + (+0.4030, -0.6057, -0.1241, -0.1276, +0.0909, +0.1808, +0.0454, -0.2005) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | game ends | +0.795 | 28.2 | 9.9 |
| 1 | original chooses this move | -0.561 | 89.2 | 16.1 |
| 2 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 3 | game ends | -0.861 | 83.6 | 8.3 |
| 4 | game ends | -0.905 | 84.1 | 5.7 |
| 5 | game ends | -0.839 | 96.8 | 5.7 |
| 6 | game ends | +0.938 | 38.4 | 3.6 |
| 7 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |

The training-selected final unit is 1. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 11 | -0.7412 | opponent has an open near-complete line | -0.600 |
| 26 | +0.4478 | move is central | +0.495 |
| 39 | +0.5544 | opponent occupies cell 4 | -0.249 |

Changing those three paths changed 6.2% of the 192 decisions. Changing three randomly selected paths changed 2.6%.

## tictactoe, VNM, constant final score, 2 final units

Score = +0.6899 + (-0.1426, -0.9331) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | opponent's chance of winning under random play | +0.823 | 82.3 | 15.6 |
| 1 | mover's chance of winning under random play | -0.828 | 60.5 | 14.6 |

The training-selected final unit is 1. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 50 | -0.3666 | opponent's chance of winning under random play | -0.611 |
| 24 | -0.2252 | number of pieces | -0.465 |
| 1 | +0.1966 | O is moving | -0.655 |

Changing those three paths changed 2.1% of the 192 decisions. Changing three randomly selected paths changed 2.1%.

## tictactoe, VNM, constant final score, 8 final units

Score = -0.0936 + (-0.0793, +0.1962, +0.0010, -0.3060, -0.4196, +0.1158, -0.0106, +0.2260) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | game ends | -0.916 | 86.7 | 12.0 |
| 1 | mover's chance of winning under random play | +0.351 | 100.0 | 5.2 |
| 2 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 3 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 4 | mover's chance of winning under random play | -0.838 | 83.1 | 22.9 |
| 5 | game ends | +0.924 | 78.9 | 12.0 |
| 6 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 7 | game ends | -0.884 | 84.1 | 15.6 |

The training-selected final unit is 4. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 42 | +0.4962 | O is moving | -0.509 |
| 30 | -0.3382 | mover occupies cell 4 | +0.519 |
| 33 | +0.3847 | O is moving | +0.562 |

Changing those three paths changed 4.2% of the 192 decisions. Changing three randomly selected paths changed 1.0%.

## tictactoe, VNM, demonstrated final move, 2 final units

Score = +0.7541 + (-0.3721, -0.9387) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | opponent's chance of winning under random play | +0.870 | 81.5 | 18.2 |
| 1 | mover's chance of winning under random play | -0.674 | 52.4 | 12.0 |

The training-selected final unit is 0. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 1 | +0.8403 | O is moving | -0.689 |
| 24 | +0.3810 | number of pieces | -0.721 |
| 16 | +0.4120 | opponent occupies cell 4 | +0.511 |

Changing those three paths changed 5.7% of the 192 decisions. Changing three randomly selected paths changed 1.0%.

## tictactoe, VNM, demonstrated final move, 8 final units

Score = -0.1230 + (-0.0929, +0.2513, +0.0012, -0.3053, -0.4717, +0.1866, -0.0199, +0.2823) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | game ends | -0.906 | 86.6 | 11.5 |
| 1 | game ends | +0.738 | 62.9 | 7.3 |
| 2 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 3 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 4 | mover's chance of winning under random play | -0.817 | 75.5 | 17.7 |
| 5 | game ends | +0.894 | 54.8 | 10.4 |
| 6 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 7 | game ends | -0.904 | 89.9 | 14.6 |

The training-selected final unit is 4. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 30 | -0.4534 | mover occupies cell 4 | +0.206 |
| 54 | -0.3369 | number of pieces | -0.566 |
| 52 | -0.4748 | opponent's chance of winning under random play | -0.664 |

Changing those three paths changed 6.8% of the 192 decisions. Changing three randomly selected paths changed 3.1%.

## tictactoe, Copying, board alone, 2 final units

Score = +0.3062 + (-0.6494, -0.6734) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 1 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |

The training-selected final unit is 0. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 26 | -0.1167 | mover occupies cell 4 | -0.472 |
| 23 | -0.1229 | mover occupies cell 4 | +0.500 |
| 17 | -0.1089 | opponent occupies cell 0 | +0.577 |

Changing those three paths changed 0.0% of the 192 decisions. Changing three randomly selected paths changed 0.0%.

## tictactoe, Copying, board alone, 8 final units

Score = -0.2055 + (-0.0211, +0.3039, +0.0580, -0.3033, -0.0876, +0.2896, -0.0070, +0.0353) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 1 | original chooses this move | +0.185 | 53.8 | 8.3 |
| 2 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 3 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 4 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 5 | game ends | +0.884 | 55.5 | 25.0 |
| 6 | placement 0 | +0.038 | 0.1 | 0.0 |
| 7 | game ends | -0.889 | 82.6 | 4.2 |

The training-selected final unit is 5. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 62 | -0.5183 | game ends | -0.704 |
| 25 | -0.6477 | mover occupies cell 2 | -0.453 |
| 13 | -0.4053 | opponent's chance of winning under random play | +0.678 |

Changing those three paths changed 3.6% of the 192 decisions. Changing three randomly selected paths changed 2.1%.

## connect4, Copying, board and move, 2 final units

Score = +0.1938 + (-0.4706, -0.5838) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 1 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |

The training-selected final unit is 0. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 62 | -0.1330 | number of pieces | -0.878 |
| 26 | -0.1302 | number of pieces | -0.787 |
| 21 | -0.1175 | number of pieces | -0.841 |

Changing those three paths changed 0.0% of the 160 decisions. Changing three randomly selected paths changed 0.0%.

## connect4, Copying, board and move, 8 final units

Score = +0.2018 + (-0.2153, -0.2656, +0.1143, -0.2886, -0.0685, -0.0019, -0.2097, -0.2148) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 1 | original chooses this move | -0.731 | 98.2 | 12.5 |
| 2 | mover has an open near-complete line | -0.682 | 100.0 | 4.4 |
| 3 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 4 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 5 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 6 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 7 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |

The training-selected final unit is 1. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 10 | +0.5148 | number of pieces | -0.608 |
| 6 | -0.5422 | number of pieces | -0.317 |
| 38 | -0.5388 | number of pieces | -0.532 |

Changing those three paths changed 2.5% of the 160 decisions. Changing three randomly selected paths changed 0.6%.

## connect4, VNM, constant final score, 2 final units

Score = +0.6422 + (-0.1200, -0.7448) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | game ends | -0.707 | 97.5 | 24.4 |
| 1 | mover's chance of winning under random play | -0.573 | 89.4 | 20.0 |

The training-selected final unit is 0. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 2 | +0.2775 | number of pieces | -0.859 |
| 15 | +0.3719 | mover has an open near-complete line | -0.715 |
| 40 | -0.6610 | mover completes a line | +0.546 |

Changing those three paths changed 6.9% of the 160 decisions. Changing three randomly selected paths changed 4.4%.

## connect4, VNM, constant final score, 8 final units

Score = -0.2782 + (+0.0950, -0.0160, +0.1002, +0.0610, +0.0264, -0.0016, -0.1199, +0.3380) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 1 | mover completes a line | -0.500 | 100.0 | 8.1 |
| 2 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 3 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 4 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 5 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 6 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 7 | mover's chance of winning under random play | +0.759 | 98.4 | 36.9 |

The training-selected final unit is 7. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 21 | -0.2182 | number of pieces | -0.809 |
| 29 | +0.3245 | opponent has an open near-complete line | -0.514 |
| 35 | +0.2348 | opponent occupies cell 32 | -0.353 |

Changing those three paths changed 15.0% of the 160 decisions. Changing three randomly selected paths changed 6.9%.

## connect4, VNM, demonstrated final move, 2 final units

Score = +0.5433 + (-0.1165, -0.7166) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | number of pieces | -0.695 | 99.8 | 36.2 |
| 1 | number of pieces | +0.751 | 76.1 | 21.2 |

The training-selected final unit is 0. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 15 | +0.3225 | number of pieces | -0.774 |
| 2 | +0.2339 | number of pieces | -0.710 |
| 19 | +0.3100 | opponent occupies cell 33 | -0.339 |

Changing those three paths changed 15.6% of the 160 decisions. Changing three randomly selected paths changed 15.6%.

## connect4, VNM, demonstrated final move, 8 final units

Score = -0.2292 + (+0.0828, +0.0318, +0.1034, +0.0735, +0.0253, -0.1170, -0.1398, +0.4052) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 1 | mover completes a line | -0.516 | 100.0 | 16.9 |
| 2 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 3 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 4 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 5 | mover's chance of winning under random play | -0.566 | 95.3 | 32.5 |
| 6 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 7 | mover completes a line | +0.969 | 15.7 | 15.0 |

The training-selected final unit is 7. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 19 | +0.2854 | number of pieces | -0.736 |
| 1 | -0.3094 | opponent occupies cell 22 | -0.043 |
| 6 | -0.3365 | number of pieces | -0.762 |

Changing those three paths changed 3.8% of the 160 decisions. Changing three randomly selected paths changed 3.8%.

## connect4, Copying, board alone, 2 final units

Score = +0.8905 + (-0.3795, -0.7498) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | original chooses this move | -0.414 | 96.7 | 16.2 |
| 1 | number of pieces | -0.513 | 83.3 | 8.1 |

The training-selected final unit is 0. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 51 | +0.3942 | opponent occupies cell 35 | +0.165 |
| 19 | +0.3002 | number of pieces | -0.729 |
| 57 | +0.2149 | number of pieces | +0.901 |

Changing those three paths changed 1.9% of the 160 decisions. Changing three randomly selected paths changed 4.4%.

## connect4, Copying, board alone, 8 final units

Score = -0.1313 + (+0.0887, +0.0166, +0.0973, +0.0754, +0.0292, -0.0066, -0.1331, +0.4733) · h.

| Unit | Candidate meaning | Held-out correlation | Active % | Change in chosen move % |
|---:|---|---:|---:|---:|
| 0 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 1 | mover occupies cell 26 | -0.439 | 100.0 | 9.4 |
| 2 | chance of a draw under random play | +0.600 | 7.0 | 1.2 |
| 3 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 4 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 5 | mover completes a line | +0.656 | 38.5 | 0.6 |
| 6 | Constant on withheld cases | +0.000 | 0.0 | 0.0 |
| 7 | original chooses this move | +0.470 | 33.5 | 28.1 |

The training-selected final unit is 7. The three largest earlier contributors by absolute incoming weight times training activation spread are listed below. The weighted sum from those inputs enters the final unit before negative values are set to zero.

| Earlier unit | Weight into selected final unit | Candidate meaning | Held-out correlation |
|---:|---:|---|---:|
| 6 | -0.4181 | number of pieces | -0.702 |
| 20 | -0.3980 | number of pieces | -0.552 |
| 21 | -0.4272 | number of pieces | -0.686 |

Changing those three paths changed 2.5% of the 160 decisions. Changing three randomly selected paths changed 1.9%.
