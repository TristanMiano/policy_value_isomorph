# Reproduce Phase VI

The three directories are independent experiments. In each, `pilot.json` contains eight pilot originals, `design.json` freezes the precision targets, power estimates, number of independent originals and fresh seeds, `repeats.json` preserves four individual fits per confirmation original, and `summary.json` and `results.md` give the estimates and paired uncertainty. Each repeated record names its original seed, collection seed, and fit seed. Train and validation data come from sequential draws of the collection generator. Test data use the collection seed plus one. Common stability cases use the original seed plus 37. [Study definitions and populations](PROTOCOL.md) · [Findings and scope](../../PHASE_VI.md)

Run from the repository root with Python and the `phase-vi` dependencies. The published numerical results used 64-bit NumPy 2.2.5 and SciPy 1.15.3 on Windows with Python 3.13.14 and one OpenBLAS thread. Matplotlib 3.10.3 drew the figures. To set the thread count in PowerShell use `$env:OPENBLAS_NUM_THREADS='1'`. In a POSIX shell use `export OPENBLAS_NUM_THREADS=1`. For a new study run each pilot first. To replay the saved confirmation design, start at the corresponding confirm command.

```sh
python -m pip install -e ".[dev,phase-vi]"
python scripts/run_phase_vi.py control pilot
python scripts/run_phase_vi.py control confirm
python scripts/run_phase_vi.py sampling pilot
python scripts/run_phase_vi.py sampling confirm
python scripts/run_phase_vi.py forecast pilot
python scripts/run_phase_vi.py forecast confirm
python scripts/plot_phase_vi.py control
python scripts/plot_phase_vi.py forecast
python scripts/report_phase_vi.py
python scripts/phase_vi_portability.py
python -c "from policy_value_isomorph.redundant_joint import enumeration; print(enumeration())"
python -m pytest -q
python scripts/demo_tictactoe.py
```

The confirmation commands regenerate the repeat and summary files. The report command checks the seed list and fit coverage before rebuilding the tables from the repeat files. The portability command verifies fixed score transformations using the same selection functions across domains and calculates all pairwise comparisons for the three research aims. The robot command prints the finite enumeration saved in `robot.json`. Figure data can be regenerated from the first confirmation seed. The forecast figure shows a model's range for an individual future measurement. The intervals in the result tables estimate uncertainty in differences between method averages.

## Verification

The complete Linux test suite ran with `python -m pytest -q` (161 tests and 11 subtests passed). The Windows command `python scripts/demo_tictactoe.py` printed sample states, recovered scores and chosen actions. Replaying each of the three frozen confirmation designs on Windows reproduced its individual repeat records byte for byte. The Phase VI fixtures cover history round-trips, physical updates, torque-score curvature, random-action normalization and unit conversion, equal motor sums, passive forecast interventions, held-out comparisons, and recalculation of the published paired means and spreads.
