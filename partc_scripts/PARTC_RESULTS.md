# Part C results: LAM in the unified harness (preliminary, Nov 27)

All numbers come from Shuaiyu's harness (primary benchmark geometry, K = 20, σ = 0.3, T = 50,000, change at 25,000), run against the tagged lock `final-lock-v1`. Unless noted, cells are Δ = 0.5 with **evaluation seeds 0–9 (n = 10)**. The full 31-cell × 50-seed grid is resumable and is being filled in; rerun `partc_scripts/partc_analysis.py` to refresh every number below.

## What was built
- `bandits/lam_final.py` provides `make_policies(env, cfg, selections)` with 8 methods:
  - `lam_per_arm`, `lam_global`: same exploration and hyperparameters; only the weight sharing differs.
  - `lam_per_arm_uniform`, `lam_global_uniform`
  - `global_gap`: control, a fixed FIFO window plus the same gap rule
  - `true_gap_lam`: true-means oracle with LAM's exact gap rule
  - `lam_ucb`, `lam_ucb_global`
- Alarms are logged at every update. An alarm is an up-crossing that follows at least 3 of that arm's own updates below the threshold, at h ∈ {0.3, 0.5, 0.7}. They are scored by B's `alarm_metrics`.
- **Regression:** in the milestone's own environment, the port scores 2,441.7 ± 88.9 vs the milestone's 2,448 (same 10 seeds).
- **Tests:** 31/31 pass (5 new).
- **Lock:**
  - LAM hyperparameters are kept from the milestone (η = 1, α = 0.001, c = 0.5, c0 = 0.1) and disclosed as such.
  - The stale-pull reset is removed, because in global LAM it would reset every arm.
  - The control window was chosen with B's 4-candidate grid on seeds 100–109: W = 32.
- **Harness fix:** `freeze_final.py` now normalises the Windows path separators in B's lock.

## Findings (n = 10, Δ = 0.5)

**1. Locality (reviewer #1, H2): per-arm memory helps, most when few arms change, and costs something when none do.**
- Locality gain = (global LAM − per-arm LAM) / global LAM, under abrupt change:

  | ρ | Gain [95% CI] | Holm p |
  |---|---|---|
  | 0.05 | +10.1% [+6.5, +13.5] | 0.052 |
  | 0.1 | +7.6% [+4.5, +10.8] | 0.022 |
  | 0.25 | +3.9% | n.s. |
  | 0.5 | −0.8% | n.s. |
  | 1 | +4.7% | n.s. |
  | 0 (stationary) | −11.9% [−20.7, −4.0] (global wins) | 0.11 |

- This is the shape Prop. 1 predicts: the gain grows as ρ falls and vanishes at large ρ.
- The stationary loss is the price of locality. Per-arm weights on rarely pulled arms are learned from about 250 pulls, while shared weights pool every pull.
- Under repeated change the gain is +1 to +4% and not significant.
- GLR-UCB local vs global restart: local wins only at ρ = 0.05 (+2.6%, Holm p = 0.051). At larger ρ, global restart is better.

**2. Exploration (reviewer #2, H1): in this geometry the gap rule does not lower the exploration tax.**
- At ρ ≤ 0.05, the true-means oracle with the gap rule has a slightly *higher* tax than uniform ε: 1,662 vs 1,627 at abrupt ρ = 0.05, and they tie at ρ = 0. The reason is that every non-best base arm sits 0.1–0.3 below the best, so gap weighting has nothing cheap to skip, and unlike uniform ε it never spends an exploratory pull on the best arm.
- Gap vs uniform within per-arm LAM:
  - ρ = 0: +67, n.s.
  - ρ = 0.05: +131, n.s.
  - ρ = 0.1–0.5: +270 to +540 (Holm p ≈ 0.03 in 5 of 8 cells)
  - ρ = 1: +180 to +260, n.s.
- So the gap rule's gain is **change-specific**: it finds changed arms sooner. It is not a cheaper tax. This reverses the milestone's U(0,1) story, so say so explicitly.

**3. Decomposition (abrupt ρ = 0.05), where the tax is the true-means oracle's regret under the same exploration rule.**

| Method | Total regret | Tax | Estimation regret |
|---|---|---|---|
| Per-arm LAM + gap | 2,034 | 1,662 | **372** |
| Global LAM + gap | 2,267 | 1,662 | 605 |
| Fixed W = 32 + gap | 2,307 | 1,662 | 645 |
| Per-arm LAM + uniform | 2,165 | 1,627 | 538 |
| Fixed W = 32 + uniform (locked-global) | 2,101 | 1,627 | 474 |

- The tax is about 80% of LAM's regret. Locality cuts the remaining estimation regret by about 40% (372 vs 605).
- LAM beats the fixed window + gap control in every complete cell, including ρ = 0 and ρ = 1. Part of the "memory gain" is therefore adapting across time scales, not just across arms. This answers the reviewer's ρ = 1 question.

**4. Baselines (abrupt ρ = 0.05).**
- Per-arm LAM ties the tuned UCBs: 2,034 vs D-UCB 2,025 and SW-UCB 2,095.
- GLR-UCB is much worse here (3,100+), but best at ρ = 1 (636).
- `lam_ucb` (per-arm, untuned bonus) is poor (4,700–6,400). Short-scale n_eff makes the bonus explode, so leave it out of the talk. `lam_ucb_global` is 2,100–3,000.

**5. Detection (reviewer #5, H6), abrupt, all ρ, 380 changed-arm events.**

| Detector | Misses | Median delay (rounds) | False alarms per 1,000 pulls (unchanged arms) |
|---|---|---|---|
| Per-arm LAM, h = 0.5 | 5.3% | 1,085 | 0.80 |
| Per-arm LAM, h = 0.7 | 4.5% | 1,312 | 0.15 |
| GLR-UCB (any threshold) | 86–90% | 320–360 | 0 |

- No "+10 round" artifacts remain. Real delays are about 1,000 rounds, set by how rarely changed arms are visited (visitation constraint).
- GLR misses most events because changed arms seldom get the ≥ 20 pulls a test needs.
- Global LAM looks faster (365 rounds, 1.6% misses, 2.2 false alarms per 1,000), but its alarms come from shared state, not the arm itself. Don't present it as an arm-level detector.
- At h = 0.3, misses rise to 15% because the uniform prior already puts 0.4 on the short scales, so there is often no up-crossing.

## Figures (in `results/final/partC/`)
- `fig2_decomposition.png`: tax vs estimation regret (stationary, abrupt and repeated at ρ = 0.05)
- `fig4_locality_gain_lam.png`: locality gain vs ρ, LAM. **Main slide.**
- `fig4b_locality_gain_glr.png`: GLR local vs global
- `fig5_detection.png`: delay and misses vs false-alarm rate
- `figC2_weff_traces.png`: W_eff for changed vs unchanged arms. Per-arm LAM forgets only on the changed arm; global LAM forgets on every arm.
- Tables: `table_regret.csv` (all methods × cells, 95% CI), `contrasts.csv` (paired differences, sign-flip p, Holm within family), `detection_tradeoff.csv`

## Caveats to state on the slides
- n = 10 seeds; the 50-seed grid comes in the final report. The Holm p-values are limited by n = 10: the smallest possible sign-flip p is about 0.002.
- LAM hyperparameters were not retuned on this grid (disclosed). The control got 4 candidates.
- Seeds 0–19 were used in earlier Part B work (disclosed by B).

## Talking points for Sheel's 4 minutes (≈ 1 min per figure)
1. **Problem:** the reviewer asked whether per-arm forgetting is what helps, or exploration. We ported LAM into Shuaiyu's harness, added a global LAM that differs *only* in sharing its mixture weights, and a true-means oracle to measure the exploration tax. It reproduces the milestone number (2,442 vs 2,448).
2. **Decomposition:** about 80% of regret is the exploration tax, which memory can't touch. Of what's left, per-arm memory removes about 40% relative to global LAM. In this geometry the gap rule doesn't reduce the tax; it helps by finding changed arms faster, so it does nothing at ρ = 0.
3. **Locality vs ρ:** +10% at ρ = 0.05, shrinking to about 0 by ρ = 0.5, and −12% when nothing changes. That is Prop. 1's qualitative prediction under bandit feedback, plus the price of learning weights from few pulls.
4. **W_eff traces + detection:** LAM forgets only where the world moved. Honest detection after fixing the metric: ~1,000-round delays, 5% misses, 0.8 false alarms per 1,000 pulls. The delay is set by visitation, which is the same constraint Part B found.
