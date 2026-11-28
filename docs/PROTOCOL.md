# Frozen experimental protocol

## Setting and additional choices

Zero-based interaction t=0,...,49999. The abrupt change first applies at t=25000. Gaussian observations are unbounded and are not clipped. All baseline reward estimates start at zero, with n_eff=0 marking absence of data.

The initial incumbent arm 0 has mean 0.3. Other initial means are drawn uniformly from [0,0.2]. A seeded permutation selects exactly round(rho*K) changing arms, nested across rho. At rho<1, selected arms exclude the incumbent and rise by Delta. At rho=1, all nonincumbents rise by Delta and the incumbent falls by Delta. Thus the best action actually changes, including at rho=1; every changed arm has total variation B_k=Delta. Sparsity and gap geometry are not independently manipulated, a limitation for testing a theoretical power law.

The drift schedule is a monotone ramp starting at t=25000, reaching its endpoint at t=30000 (5001 rewards including endpoints), then stationary. Its total local variation matches the abrupt schedule. Recovery is anchored at ramp completion, not drift onset.

## Memory and exploration

All FIFO windows count **observations of each arm**, not elapsed global rounds. A global window means the same visit-count cap W for every arm; it does not expire an unvisited arm on the global clock. W is swept over {8,32,128,512,2048,8192}. Full history is separately reported, not included in the finite-grid global oracle.

Fixed-memory means constant-gain exponential averaging with gain=2/(128+1), initialized at the first observation, giving asymptotic effective sample size 128. This is distinct from the FIFO baseline. Periodic restart clears every arm after rounds 4096,8192,..., so the next action uses empty estimators. A boundary reward is included in its completed epoch then discarded from the state.

Every method first samples an arm with n_eff=0 uniformly; otherwise it uses epsilon=0.1 uniform exploration and random-tie greedy exploitation. Restart therefore forces resampling. These choices are fixed additions to the user's core configuration, not parameters selected after seeing results.

## Interface

`update(arm, r, t)` consumes exactly one observed reward. Properties `reward`, `n_eff`, `w_eff` return length-K arrays describing post-update state. `reward` is the reward-mean estimate; n_eff is inverse sum of squared normalized observation weights, zero if empty. w_eff is the realized variance-equivalent memory horizon, equal to n_eff for these baselines. For FIFO/full history this is the number of retained observations. For EMA it is 1/sum(weights^2), not the number of stored raw rewards.

For a LAM mixture, experts share observations. Exact mixture ESS must include cross-scale covariance: if expert m assigns weight a_mi to observation i and has mixture weight p_m, use 1 / sum_i (sum_m p_m a_mi)^2. Do not pretend the expert estimates are independent. C can expose a documented approximation if exact overlap tracking is impractical. Infinity denotes full history, whose **realized** horizon is finite; never directly average an infinite nominal scale into a trace.

## Oracles

`oracle_global` chooses ONE W per (schedule,rho,Delta), minimizing total dynamic pseudo-regret averaged across the 20 evaluation seeds. It is an intentionally optimistic hindsight benchmark within a finite grid. It is not a deployable tuning procedure or an independent validation estimate. Each seed's oracle result aliases that selected W's run, preserving pairing. No per-seed window selection is performed.

`oracle_local` sets W_k = round((sigma^2*T_k^2/B_k^2)^(1/3)), clipped to [1,T], with a fixed balanced exposure T_k=T/K. B_k=0 receives W_k=T, equivalent to full history. The constant is fixed at one. Thus for the full experiment changed arms receive W=131 at Delta=.5 and W=83 at Delta=1; stable arms retain all observations. Realized visits are endogenous, so they are not substituted retrospectively into the allocation. This privileged-budget, formula-based comparator is NOT an exact best local oracle and has no guaranteed dominance over the hindsight global oracle. Person A should reconcile the exposure convention with their theorem before claiming a bound.

## Metrics and uncertainty

Dynamic pseudo-regret = sum_t [max_k mu_tk - mu_t,a_t]. It uses true means, not noisy realized reward differences. Pre/post segments split at t=25000.

The requested detection metric is explicitly an **estimator-recovery proxy**: first completion of 3 consecutive accurate visits to a changed arm, with post-update absolute mean error <= Delta/4. Intervening visits to other arms leave its streak unchanged. Delay is elapsed global rounds since the anchor, starting at 1. It is not an alarm detector and may recover due partly to noise. Stable arms are excluded. Arm-level missing recoveries remain blank/NaN and are marked right-censored. The primary aggregate is the mean of min(recovery delay, follow-up length), averaged first over changed arms then over seeds. Observed-only mean and censoring fraction are also retained. Never silently drop failed recoveries.

Per-arm w_eff traces and cumulative regret are recorded after every 250 rounds, including the final round. The saved actions allow independent regret recomputation. Initial state is not recorded. All trace plots average across 20 seeds; changed/stable groups are averaged within seed first.

Error bars are ±1.96 sample SE across seeds, descriptive normal approximations, not corrected for oracle selection or multiple comparisons. Paired local-minus-global comparisons use within-seed differences. Arm observations are not independent replicates.

## Reproducibility and costs

Geometry, potential reward noise and policy randomness use independent NumPy SeedSequence streams [seed,100], [seed,200], [seed,300]. Each method receives the same potential rewards indexed by (t,arm), not a reward sequence consumed by pull number. Geometry and noise are also coupled across rho, Delta and schedule within seed. Seeds remain independent. The policy consumes a pre-generated 3-uniform row each time regardless of branch. Tie-breaking is uniform.

The Numba runner is tested against the public Python estimator runner on full actions, estimates, cumulative regret, trace times and horizons for all baseline types, including heterogeneous local windows. Raw metrics are checkpointed at scenario boundaries; rerunning recomputes the grid rather than resuming. Manifest includes config/source SHA256 hashes, Python/NumPy versions and measured runtime. `requirements.txt` records the installed dependency versions.
