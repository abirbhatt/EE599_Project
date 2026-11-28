# Five-seed integration pilot

All policies ran for 50,000 rounds on seeds 3000–3004. This is a correctness and runtime gate, not the locked final evaluation. Windows, discount factors, and GLR settings here are provisional; no LAM policy was included.

| Schedule | rho | Method | Mean dynamic regret |
|---|---:|---|---:|
| abrupt | 0.05 | d_ucb | 3331.8 |
| abrupt | 0.05 | glr_global | 3386.2 |
| abrupt | 0.05 | glr_local | 3341.3 |
| abrupt | 0.05 | random | 15794.0 |
| abrupt | 0.05 | sw_ucb | 9934.5 |
| abrupt | 0.05 | true_gap | 1620.8 |
| abrupt | 0.05 | true_uniform | 1579.2 |
| abrupt | 0.25 | d_ucb | 3406.3 |
| abrupt | 0.25 | glr_global | 1634.1 |
| abrupt | 0.25 | glr_local | 1706.9 |
| abrupt | 0.25 | random | 16154.9 |
| abrupt | 0.25 | sw_ucb | 8874.7 |
| abrupt | 0.25 | true_gap | 1462.4 |
| abrupt | 0.25 | true_uniform | 1610.2 |
| abrupt | 1.00 | d_ucb | 3523.8 |
| abrupt | 1.00 | glr_global | 819.7 |
| abrupt | 1.00 | glr_local | 882.8 |
| abrupt | 1.00 | random | 8138.2 |
| abrupt | 1.00 | sw_ucb | 6240.7 |
| abrupt | 1.00 | true_gap | 746.5 |
| abrupt | 1.00 | true_uniform | 810.4 |
| drift | 0.05 | d_ucb | 3416.9 |
| drift | 0.05 | glr_global | 3021.2 |
| drift | 0.05 | glr_local | 2971.7 |
| drift | 0.05 | random | 14888.2 |
| drift | 0.05 | sw_ucb | 9727.4 |
| drift | 0.05 | true_gap | 1523.8 |
| drift | 0.05 | true_uniform | 1487.2 |
| repeated | 0.05 | d_ucb | 3778.3 |
| repeated | 0.05 | glr_global | 3662.1 |
| repeated | 0.05 | glr_local | 3570.4 |
| repeated | 0.05 | random | 13355.9 |
| repeated | 0.05 | sw_ucb | 9296.9 |
| repeated | 0.05 | true_gap | 1370.9 |
| repeated | 0.05 | true_uniform | 1336.3 |
| stationary | 0.00 | d_ucb | 4133.2 |
| stationary | 0.00 | glr_global | 613.2 |
| stationary | 0.00 | glr_local | 613.2 |
| stationary | 0.00 | random | 9702.9 |
| stationary | 0.00 | sw_ucb | 8253.3 |
| stationary | 0.00 | true_gap | 987.4 |
| stationary | 0.00 | true_uniform | 970.5 |

The exact random-policy and uniform-epsilon oracle expectations are in `pilot_summary.csv`; the independent verification is in `pilot_verification.json`. The true-gap reference uses staleness/(true gap+c), so its tax is conditional on that precise rule. The final LAM port must match this convention or replace the reference before cross-policy interpretation. All final claims require separate tuning, locking, and the 50-seed integrated grid.
