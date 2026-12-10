# Selective Forgetting in Non-Stationary Bandits

EE599 final project: Abir Bhatt, Shuaiyu Jiang, Sheel Shah.

We study whether **per-arm memory** helps when only a fraction ρ of a bandit's arms change. The repo contains the benchmark (20-arm Gaussian bandit, T = 50,000), the global-memory and UCB-family baselines, the privileged selective-retention references, **Local Adaptive Memory (LAM)** with its shared-weight control, and every per-seed result behind the report.

## Layout

| Path | Contents |
|---|---|
| `bandits/` | Environments (`environment.py`, `final_environment.py`), estimators and baselines (`estimators.py`, `final_policies.py`), selective-retention studies (`sensitivity.py`, `confirmation.py`), LAM (`lam_final.py`), metrics and statistics |
| `configs/` | Frozen configurations: `frozen.json` (core grid), `sensitivity.json`, `confirmation.json`, `final_report.json` (31-cell final grid), `lam_final.json`, `final_hypotheses.json` |
| `run_experiments.py` | Core single-change baseline grid → `results/full/` |
| `tune_final_baselines.py`, `reconcile_locality_lock.py`, `tune_lam_control.py`, `freeze_final.py` | Tuning on seeds 100–109 and the git-tagged lock (`results/final/final_lock.json`) |
| `run_final_cell.py`, `run_glr_detection_sweep.py`, `partc_scripts/lam_alarm_sweep.py` | Run one final-grid cell / seed, and the detection sweeps |
| `partc_scripts/launch_mac.py`, `launch_det.py`, `run_mac.sh`, `run_final_local.py`, `scripts/final_array.sbatch` | Resumable parallel launchers (laptop or Slurm) |
| `analyze_final_grid.py`, `partc_scripts/partc_analysis.py`, `partc_scripts/gain_table.py` | Tables, figures and paired statistics |
| `results/final/` | All final-grid outputs (see below) |
| `docs/` | Experimental protocols |
| `tests/` | Unit tests (`python -m pytest -q`) |

## Setup

Python 3.11 or newer.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Reproducing the final 50-seed grid

The formal runner only runs at a git-tagged commit whose locked sources match `results/final/final_lock.json`. Use the `final-submission` tag.

```
git checkout final-submission
bash run_mac.sh                                  # 31 cells x 50 seeds x 26 policies, resumable
python partc_scripts/launch_det.py               # detection sweeps
python analyze_final_grid.py                     # Table 1, Figure 3 -> results/final/analysis/
python partc_scripts/partc_analysis.py 50        # LAM figures and tables -> results/final/partC/
python partc_scripts/gain_table.py               # paired gains, all cells -> partC/gains_all_cells.csv
```

On a 10-core laptop the grid takes about 40 minutes and the detection sweeps about 10 minutes. Existing per-seed files are skipped, so the analysis scripts can be run directly on the included results.

## Results included

- `results/final/evaluation/`: per-seed regret for every method and cell (1,550 files), plus alarm logs
- `results/final/lam_detection/`, `results/final/detection_sweep/`: LAM and GLR detection events
- `results/final/analysis/`: Table 1, Figure 3, paired hypothesis tests
- `results/final/partC/`: decomposition, locality, detection and baseline tables and figures
- `results/final/RESULTS_50seed.md`: summary of the final numbers
- `results/full/`: core single-change baseline grid

Seeds: evaluation 0–49 (0–19 overlap earlier baseline work), tuning 100–109, pilot 3000–3004, confirmation study 2000–2049.

## Acknowledgments

We used Claude (Anthropic) as an AI assistant for porting and testing code, running and analysing experiments, producing figures, and drafting text; the authors directed the work and checked all results.
