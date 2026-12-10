# EE599 final results: 50-seed grid (Dec 9, 2026)

Replaces the 10-seed numbers in `EE599_partC_results_2026-11-27.md` for the final report. The 10-seed doc was the source for the presentation and is kept for reference.

## Run
- **Code:** the same locked code as the presentation (`final-lock-v1-run`, commit `9326aad`). All 1,550 result files carry this hash. No code changed after the lock.
- **Grid:** 31 cells (stationary, plus 3 schedules × ρ ∈ {0.05, 0.1, 0.25, 0.5, 1} × Δ ∈ {0.5, 1.0}) × evaluation seeds 0–49 × 26 methods. No failures.
- **Reproducibility:** the Mac run reproduces the Nov 27 cloud results exactly; seeds checked match bit-for-bit.
- **Detection sweeps:** LAM thresholds h ∈ {0.3, 0.5, 0.7} (abrupt and repeated cells) and GLR thresholds 5–25 (abrupt cells), all at Δ = 0.5, seeds 0–49. Fig. 5 uses the abrupt cells.
- **Statistics:**
  - Gains are the mean over seeds of the paired relative difference, (a − b)/a, so a positive value means b is better.
  - 95% CIs are paired bootstrap (10,000 resamples). p-values come from a paired sign-flip test.
  - Holm correction is applied across all 31 cells within each comparison family. With 10,000 flips, the smallest Holm p possible is 0.003.
- **Disclosures to keep in the report:**
  - LAM hyperparameters come from the milestone and were not retuned.
  - The control window got B's 4-candidate grid.
  - Seeds 0–19 were used in earlier Part B work.

## Files (in `results/final/` of the run folder)
| File | What |
|---|---|
| `analysis/table1.csv`, `analysis/summary.csv` | Shuaiyu's Table 1 (all methods × cells, 95% CI) |
| `analysis/figure3_regret_vs_sparsity.png/.pdf` | Fig. 3: regret vs ρ per schedule (Δ = 0.5) |
| `analysis/paired_hypotheses.csv` | B's pre-registered paired tests |
| `partC/table_regret.csv` | Every method × cell: mean regret, CI, exploration/exploitation split |
| `partC/gains_all_cells.csv` | **Main contrast table**: 7 comparison families × 31 cells, % gain, CI, Holm p |
| `partC/contrasts.csv` | Absolute-difference contrasts (Δ = 0.5), Holm within each schedule |
| `partC/fig2_decomposition.png` | Fig. 2: exploration tax vs estimation regret |
| `partC/fig4_locality_gain_lam.png` | Fig. 4: locality gain vs ρ (**main figure**) |
| `partC/fig4b_locality_gain_glr.png` | GLR local vs global restart |
| `partC/fig5_detection.png`, `partC/detection_tradeoff.csv` | Fig. 5: detection delay and misses vs false alarms |
| `partC/figC2_weff_traces.png` | W_eff traces (abrupt ρ = 0.05, seeds 0–9, illustrative) |
| `partC_10seed/` | The presentation's 10-seed outputs, for comparison |

## Headline results

### 1. Locality (H2): per-arm memory helps when few arms change, and costs the most when none do
Per-arm LAM vs global LAM: same exploration, same hyperparameters; only the sharing of mixture weights differs. Positive = per-arm better. * = Holm p < 0.05.

| ρ | Abrupt Δ=0.5 | Abrupt Δ=1.0 | Repeated Δ=0.5 | Repeated Δ=1.0 | Drift Δ=0.5 | Drift Δ=1.0 |
|---|---|---|---|---|---|---|
| 0 (stationary) | **−16.5%*** [−22.5, −11.2] | | | | | |
| 0.05 | **+10.3%*** [+6.3, +14.4] | +4.6%* | +4.9% | +6.3%* | **+10.6%*** | +7.3%* |
| 0.1 | +5.1%* [+2.2, +7.9] | +3.1% | +2.2% | +7.3%* | +5.7% (p = 0.054) | +6.2%* |
| 0.25 | +0.2% | −0.6% | +0.2% | +6.0%* | −0.7% | +2.5% |
| 0.5 | −7.3% (p = 0.076) | −2.5% | +0.7% | +8.7%* | −7.3% | +1.5% |
| 1 | −3.2% | +1.4% | −0.4% | −5.7% | +0.9% | +3.1% |

- The shape Prop. 1 predicts holds and is now significant. The gain is largest at ρ = 0.05 (about +10%), shrinks with ρ, and is gone by ρ = 0.25 under abrupt change and drift. Drift replicates abrupt almost exactly.
- **The price of locality is larger than the 10-seed estimate:** −16.5% at ρ = 0 (was −11.9%, n.s.). Per-arm weights on rarely pulled arms learn from far fewer pulls than one shared weight vector. Abrupt ρ = 0.5 also leans negative (−7.3%, p = 0.076).
- **Repeated change at Δ = 1.0 is the exception:** per-arm wins significantly at every ρ up to 0.5 (+6 to +9%). With a large shift that toggles every 5,000 rounds, global weights are pulled back and forth by every changing arm.
- **GLR-UCB, local vs global restart:** local wins only at ρ = 0.05 (abrupt +2.7%*, drift +3.8%*, repeated +7.5%*). At ρ ≥ 0.25, local loses by 16–86%. Restarting only the alarmed arm leaves the other changed arms stale.

### 2. Decomposition (H1): the exploration tax is most of LAM's regret
Tax = regret of a true-means oracle under the same exploration rule. Estimation regret = total − tax.

| Cell | Tax (gap rule) | Per-arm LAM: total / estimation | Global LAM: total / estimation | Estimation-regret cut from locality |
|---|---|---|---|---|
| Stationary | 950 | 1,174 / 224 | 1,009 / 59 | global better |
| Abrupt ρ = 0.05 | 1,650 | 2,122 / 472 | 2,411 / 761 | **38%** |
| Repeated ρ = 0.05 | 1,369 | 2,127 / 758 | 2,274 / 904 | 16% |
| Drift ρ = 0.05 | 1,547 | 1,897 / 350 | 2,163 / 616 | 43% |

- The tax is 78% of per-arm LAM's regret at abrupt ρ = 0.05. Memory can only act on the rest.
- Per-arm LAM beats the fixed-window + gap control (W = 32) in all 31 cells, by +2.5% to +33%. The gain is significant in 30; drift ρ = 0.05, Δ = 0.5 (+2.5%) is the only one that isn't. This includes ρ = 0 (+22%) and ρ = 1 (+28%). So much of the memory gain is adapting **across time scales**, not across arms, which answers the reviewer's ρ = 1 question.

**Gap vs uniform exploration** (per-arm LAM):
- No difference at ρ ≤ 0.05: +0.6% abrupt, +0.9% drift, +0.8% stationary, all n.s.
- Large and significant at ρ = 0.1–0.5: +9% to +38%. It also helps under repeated change at every ρ except Δ = 1.0, ρ = 1, where it is −12.5%*.
- **Refinement of the 10-seed story:** at ρ = 0.05 the gap rule's oracle tax is slightly *higher* than uniform's (1,650 vs 1,613), as before. At ρ ≥ 0.1 it is *lower* (abrupt Δ = 0.5: 1,577 vs 1,657 at ρ = 0.1, 1,277 vs 1,552 at 0.25, 954 vs 1,273 at 0.5). Once several arms have dropped, there are far-below arms that the gap rule can cheaply skip. So the gap rule's gain is partly a cheaper tax after the change, and partly finding changed arms sooner.

### 3. Baselines (H4): LAM is not the best algorithm overall
Best learned method by mean regret, out of locked-global, fixed+gap, per-arm/global LAM, SW-UCB, D-UCB, GLR global/local and LAM-UCB-global:

| Regime | Winner | Per-arm LAM |
|---|---|---|
| Repeated, ρ ≤ 0.1 (both Δ) | **Per-arm LAM** | 1st (e.g. 2,127 vs next best 2,274 at ρ = 0.05, Δ = 0.5) |
| Drift ρ = 0.05, Δ = 0.5 | **Per-arm LAM** | 1st (1,897) |
| Abrupt or drift, ρ ≤ 0.1, Δ = 1.0 | D-UCB / SW-UCB | 4th–6th; D-UCB is 26–92% better |
| Abrupt ρ = 0.05, Δ = 0.5 | D-UCB (2,035) | 3rd (2,122, −4.7% vs D-UCB, p = 0.055) |
| Most cells with ρ ≥ 0.1, and stationary | GLR-UCB (global restart) | 2nd–5th |

- Per-arm LAM beats D-UCB in 26 of 31 cells (25 significant) and SW-UCB in 26 of 31 (25 significant). It loses significantly to each in 4: abrupt and drift at ρ ≤ 0.1, Δ = 1.0. It beats locked-global in all 31 (29 significant; drift ρ = 0.05 is n.s. at both Δ).
- GLR-UCB's advantage comes from being UCB-based: it pays no ε = 0.1 tax. At ρ = 0 it scores 340 vs per-arm LAM's 1,174, of which 950 is tax.
- **"Ties the tuned UCBs" from the presentation no longer holds.** At abrupt ρ = 0.05, Δ = 0.5, LAM is about 5% behind D-UCB.
- LAM-UCB (untuned bonus) stays poor: per-arm 3,500–5,100; global 2,600–3,300 at abrupt Δ = 0.5. Keep it in an appendix as a negative result.
- Sanity: the random policy scores 7,900–28,000 across cells, far above every learned method.

### 4. Detection (H6): an honest metric, with delays set by visitation
Abrupt change, all ρ, Δ = 0.5, seeds 0–49: **1,900 changed-arm events**. An alarm is an up-crossing of short-scale weight after at least 3 of the arm's own updates below the threshold. A miss is no alarm within 5,000 rounds. False alarms are counted per 1,000 pulls of unchanged arms.

| Detector | Threshold | Misses | Median delay (rounds) | False alarms / 1,000 pulls |
|---|---|---|---|---|
| Per-arm LAM + gap | h = 0.3 | 12.6% | 975 | 2.17 |
| Per-arm LAM + gap | **h = 0.5** | **4.4%** | **1,203** | **0.91** |
| Per-arm LAM + gap | h = 0.7 | 4.0% | 1,411 | 0.24 |
| Per-arm LAM + uniform ε | h = 0.7 | 0.4% | 1,431 | 0.28 |
| Global LAM + gap | h = 0.5 | 0.7% | 313 | 2.29 |
| GLR-UCB, global restart | any of 5–25 | 89% | 690–717 | 0 |
| GLR-UCB, local restart | any of 5–25 | 86–87% | 361–503 | 0 |

- Per-arm LAM detects about 96% of changes with a median delay of about 1,200 rounds. Raising the threshold to 0.7 cuts false alarms by about 4× and costs about 200 rounds of delay.
- The delay is set by how rarely changed arms are pulled (visitation), not by the estimator. The same constraint shows up in Part B.
- GLR's test almost never fires on changed arms, because they rarely reach the ≥ 20 pulls a test needs. It has zero false alarms for the same reason.
- Global LAM looks faster, but its alarms come from shared weights moved by other arms. Don't present it as an arm-level detector.
- **H6 verdict:** LAM's weights give a usable change signal, but not a fast one, and no claim of near-instant detection survives. The milestone's "0/760 missed" and "+10 rounds" claims stay removed.
- Changes from 10 seeds: misses at h = 0.5 went from 5.3% to 4.4%, delay from 1,085 to 1,203, false alarms from 0.80 to 0.91 per 1,000. GLR-global's median delay went from about 330 to about 700 (that median covers only the 11% of events it catches).

## What changed from the 10-seed presentation
| Claim (Nov 27, n = 10) | 50 seeds | Action |
|---|---|---|
| Locality +10.1% at ρ = 0.05, Holm p = 0.052 | +10.3% [+6.3, +14.4], Holm p = 0.003 | Now significant: strengthen the claim |
| +7.6% at ρ = 0.1 | +5.1% [+2.2, +7.9]* | Smaller, still significant |
| Stationary −11.9%, n.s. | −16.5%*, significant | State the cost of locality firmly |
| ρ = 0.5: −0.8% | −7.3%, p = 0.076 | Mention that per-arm leans worse at large ρ |
| Repeated: +1 to +4%, n.s. | Δ = 0.5: n.s. except ρ = 0.05 (CI excludes 0, Holm n.s.); Δ = 1.0: +6 to +9%* | New finding at Δ = 1.0 |
| Locality cuts estimation regret about 40% (372 vs 605) | 38% (472 vs 761) | Same story, new numbers |
| Tax about 80% of LAM regret | 78% | Same |
| Gap rule doesn't lower the tax | True at ρ ≤ 0.05; lowers it at ρ ≥ 0.1 | Refine the wording |
| Per-arm LAM ties tuned UCBs (2,034 vs 2,025 / 2,095) | 2,122 vs D-UCB 2,035 / SW-UCB 2,089 | Say "slightly behind" instead |
| GLR local wins only at ρ = 0.05 (+2.6%) | +2.7%*, and the same at drift and repeated | Same |
| Detection: 5.3% misses, ~1,085 delay, 0.80 false alarms / 1,000 | 4.4%, 1,203, 0.91 (1,900 events) | Update numbers |
| — | Drift (new): replicates abrupt | Add |
| — | Δ = 1.0 (new): UCBs win at small ρ | Add, with an explanation |

## Suggested framing for the report
1. **Contribution:** a controlled test of per-arm (local) vs shared (global) forgetting, holding everything else fixed. Locality pays when few arms change (+10% at ρ = 0.05, replicated under drift) and costs when none do (−16%), as Prop. 1 predicts qualitatively.
2. **Exploration dominates regret** under ε-greedy (78% at ρ = 0.05), which is why GLR-UCB, a UCB method with no ε tax, wins most cells. Memory design matters inside the remaining ~20%.
3. **LAM is competitive, not dominant.** It is best under repeated change at small ρ, where multi-scale memory and locality both help. UCBs win when changes are large and rare (Δ = 1.0, small ρ), and GLR wins when many arms change.
4. **Natural future work:** locality inside a UCB-style method, since LAM-UCB with an untuned bonus failed.
