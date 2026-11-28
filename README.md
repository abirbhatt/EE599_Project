# EE 599 — Part B: environments, baselines and experiment harness

This implements Person B's bandit milestone from `EE_599_proposal.pdf` and the revised team plan. The original proposal files are preserved. Person A's theorem and Person C's LAM/exploration algorithm are not claimed as implemented.

For the current consolidated findings, start with `docs/BASELINES_WRITEUP.md` and `results/confirmation/analysis.md`. Original baseline results, exploratory tuning, and independent confirmation are stored separately so their different claims remain distinguishable.

## Run

Python 3.12 was used. On this machine a working interpreter and dependencies are already installed under `.runtime/python/` (excluded from version control).

```powershell
.runtime/python/python.exe -m pytest -q
.runtime/python/python.exe run_experiments.py
.runtime/python/python.exe analyze_results.py
```

On another machine, create a Python environment, `python -m pip install -r requirements.txt`, then use `python` for the same commands. Run from this project directory. For a quick trial: `python run_experiments.py --smoke --output results/smoke`. The analysis script targets the full frozen grid. Do not mix smoke and full results in the same output folder.

On Windows, `./run_all.ps1` runs tests, experiments, analysis and full result verification in order; `./run_all.ps1 -SkipExperiments` checks and rebuilds the existing results. `python make_handoff.py` creates `deliverables/EE599_PartB.zip` containing code, docs, proposal and all results, excluding the local runtime.

## Deliverables

- `configs/frozen.json`: frozen experiment and explicit additional design decisions.
- `bandits/environment.py`: abrupt and linear-drift environments, true local variation budgets, common random numbers.
- `bandits/estimators.py`: frozen Estimator protocol and four baseline classes; formula-based local oracle allocation.
- `bandits/runner.py`: public plugin runner plus tested equivalent Numba acceleration for baseline runs.
- `bandits/metrics.py`: dynamic pseudo-regret and censored recovery delay.
- `run_experiments.py`: 20-seed paired experiments and hindsight global-window selection.
- `analyze_results.py`: tables, error bars, window sweeps, horizon traces and English report.
- `results/full/`: completed experiments, raw per-seed metrics, compressed traces/actions, plots and analysis.
- `docs/PROTOCOL.md`: exact conventions and limitations.
- `docs/HANDOFF.md`: teammate integration and ownership.
- `tests/test_core.py`: correctness and reference/accelerated equivalence tests.

Start with `docs/PART_B.md`, `results/full/baselines_analysis.md`, and `results/full/figures/regret_vs_sparsity.png`. Project documentation and the handoff archive are in English. A separately requested Chinese research report is stored outside the handoff archive.

## Follow-up sensitivity study

The additional study is separate from the original frozen experiment. It tunes both global and privileged local windows on 10 training seeds, then evaluates locked choices on 20 new seeds. It includes the original environments and two repeated-change environments. See `docs/SENSITIVITY_PROTOCOL.md` for all changed assumptions and `results/sensitivity/analysis.md` for the complete results.

```powershell
.runtime/python/python.exe run_sensitivity.py
.runtime/python/python.exe audit_global_envelope.py
.runtime/python/python.exe analyze_sensitivity.py
.runtime/python/python.exe verify_sensitivity.py
```

The separate Chinese follow-up report is outside the English handoff archive. The local methods in this study remain privileged fixed-window comparators, not learned LAM.

## Independent confirmation and mechanism controls

`configs/confirmation.json` locks settings for 50 fresh seeds and compares one jump with five jumps under matched reward geometry. It also compares memory structures at the same short window and exploration probability. See `docs/CONFIRMATION_PROTOCOL.md`, `results/confirmation/analysis.md`, and the consolidated report section in `docs/BASELINES_WRITEUP.md`.

```powershell
.runtime/python/python.exe run_confirmation.py
.runtime/python/python.exe analyze_confirmation.py
.runtime/python/python.exe verify_confirmation.py
```

No parameters are retuned in this stage. Recovery is censored separately at the next change, and primary comparisons include a prespecified multiplicity adjustment.

## Original experiment scope

K=20, Gaussian sigma=0.3, T=50,000, change onset=T/2, rho in {0.05,0.1,0.25,0.5,1}, Delta in {0.5,1}, seeds 0–19. Both abrupt and drift schedules are fully evaluated. This gives 400 environment/seed scenarios × 10 executed methods = 4,000 trajectories (200 million interaction rounds); oracle-global adds 400 aliases selected from the already executed window runs. No network service or remote repository is required.

## Final-report integration

The compact teammate transfer is `deliverables/EE599_Team_Integration_Handoff.zip`; its `START_HERE.md` explains the estimator and policy interfaces, random-number streams, environment semantics, traces, and alarm scoring. The unified final-report protocol is in `docs/FINAL_PROTOCOL.md`, with its pinned configuration in `configs/final_report.json`. Run `python run_final_pilot.py` for B-owned reference and index-policy checks; `tune_final_baselines.py` tunes B-owned methods on seeds 100–109, then `reconcile_locality_lock.py` selects a matched GLR setting. `run_final_cell.py` requires the C-owned LAM plugin and a tagged final lock for formal evaluation. `run_final_local.py` and `scripts/final_array.sbatch` are the local and CARC launchers. `analyze_final_grid.py` generates the main figure and table after all 31×50 cell/seed files exist. These final-grid scripts are separate from the completed Part B studies above.

