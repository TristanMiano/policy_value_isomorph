# Phase VII experiments and reproduction

The [plain-language report](../../PHASE_VII.md) compares three originals, meaning fixed rules for choosing the next action. A two-token generator emits colors in response to a request, a published text model supplies the next token of a prompt, and a tool-using agent can read a hidden bit before answering a question. The finite examples permit exact comparisons with the originals. The learned copies of the color generator are tested on requests withheld from fitting. [Rules, training loss, populations, budgets and methods](PROTOCOL.md)

## Archived evidence

| Study | Question | Files |
|---|---|---|
| Access | Which observations help copy the favorite, predict its replacement or match all next-token probabilities? | [Measurements and paired differences](access/results.md) · [Individual fits](access/repeats.json) |
| Query budget | With six questions per prefix, how does asking about all six pairs compare with drawing six tokens? | [Measurements](budget/results.md) · [Individual fits](budget/repeats.json) |
| Whole outputs | How closely do token probability products and a direct whole-string fit recover the complete distribution? What changes with an externally supplied reward? | [Measurements](trajectory/results.md) · [Individual fits](trajectory/repeats.json) |
| Stability | How much does the output change when changing only offered options or only the fitted weights? | [Measurements](stability/results.md) · [Crossed menus and fits](stability/repeats.json) |
| Sampling | How does concentrating probability on highly ranked tokens change copying, task success and response to a removed choice? | [Measurements](sampling/results.md) · [Individual fits](sampling/repeats.json) |
| Fixed language and agent panels | How much do numerical scores, alternative choices and outcomes change on these particular prompts and tool requests? | [Tables](fixed_results.md) · [Exact panel aggregates](interventions.json) · [Letter prompts](language.json) · [Color-word prompts](language_colors.json) · [Every tool call](agent_atlas.json) |
| Exact choice control and fit errors | How far apart can two generators be when all their deterministic choices match? What do two actual disagreements look like? | [All-menu construction](identical_choices.json) · [Observed counts and fitted predictions](fit_examples.json) |

Each repeated study directory includes `pilot.json` (eight independent originals), `design.json` (planned sample size, precision, power and confirmation seeds), `repeats.json` (individual fits grouped by original), and `summary.json` (mean, sample standard deviation, paired changes, intervals and p-values). The two wordings of a request always stay in the same split. New initial weights within one original are repeated measurements of that original. The recorded confidence intervals use the 16 independently generated originals as their units. Each results table gives the target and attained interval half-width. [Design](PROTOCOL.md#replication-and-access-comparisons)

## Run from the repository root

Install the numerical dependencies with `python -m pip install -e ".[dev,phase-vii]"`. Repeating the language-model inference additionally requires `python -m pip install -e ".[phase-vii,language-model]"`. Read the saved prompt scores to reproduce the fixed-panel comparisons without downloading the model.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python scripts/replay_phase_vii.py
python scripts/phase_vii_agent.py
python scripts/phase_vii_interventions.py
python scripts/report_phase_vii.py
```

The replay checks every archived numerical result from all 80 confirmation originals, recording elapsed seconds for each original. The other commands rebuild the tool-call table, fixed-panel comparisons, human-readable tables and fit examples. To generate the synthetic data from scratch, run the two stages in order for each study. In a POSIX shell, use `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` for the same thread limits.

```powershell
foreach ($study in "access", "budget", "trajectory", "stability", "sampling") {
    python scripts/run_phase_vii.py $study pilot
    python scripts/run_phase_vii.py $study confirm
}
python scripts/report_phase_vii.py
```

To reproduce the real text-model scores, run the following before rebuilding the fixed-panel comparisons. The loader requests the pinned public checkpoint and its tokenizer. For an offline run add `--local-path` with a directory containing that snapshot. Model weights are external to the repository. The offline runner checks the recorded file fingerprints. The archived results use 32-bit model weights, two CPU threads, PyTorch 2.8.0 and Transformers 4.55.3. Every language prompt records all four raw scores and full-vocabulary probabilities of its four answers, full and restricted favorites, all pair-win counts, a fresh restricted reply, and one unrestricted draw. The exact prompt menu comparisons use probabilities and direct evaluations. [Pinned model files](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)

```sh
python scripts/phase_vii_language.py --panel letters
python scripts/phase_vii_language.py --panel colors
python scripts/phase_vii_interventions.py
python scripts/report_phase_vii.py
```

## Cost and boundaries

The archived single-thread replay measured 0.0305 ± 0.0035 seconds per original for the access study, 0.0137 ± 0.0026 for equal budgets, 0.0157 ± 0.0017 for whole outputs, 0.0175 ± 0.0033 for stability and 0.0139 ± 0.0016 for sampling. Each timing summarizes 16 independent originals and ± gives the sample standard deviation. [Individual timings and software versions](costs.json)

The synthetic replay stores the mean, sample standard deviation and all 16 measured elapsed times per study, in seconds per original including both partitions, all fitted methods and evaluation. The timing includes computation and excludes process startup. NumPy, SciPy, Python and operating system versions accompany the measurements. Timings depend on machine load. For counts of original queries, readouts and generated tokens, see the main report. The tool task is enumerated locally and uses zero external service calls. Its table contains four choices at four initial histories and two choices at each of 16 histories after a read. The language panels used one model evaluation per unique prompt and reused its scores across menus. A remote service exposing only the winner may charge for each question. [Per-original elapsed times](costs.json) · [Observation and evaluation costs](../../PHASE_VII.md#what-the-experiments-measure)
