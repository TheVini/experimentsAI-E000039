Idle power 17.9 W (mean of 20 windows). Net energy per sample in microjoules, mean +- std over 10 rounds.

| Arm | Params | Train: net uJ/sample | Train: samples/s | Train: gross uJ/sample | Infer: net uJ/sample | Infer: samples/s | Mean utilization (%) |
|---|---|---|---|---|---|---|---|
| dense | 102410 | 17.21 +- 0.96 | 1841612 | 26.96 | 6.929 +- 0.548 | 8872107 | 36 |
| wht | 5130 | 59.81 +- 2.37 | 1410682 | 72.57 | 17.218 +- 0.737 | 6143700 | 62 |
| dense_tern | 102410 | 18.07 +- 0.85 | 1568913 | 29.47 | 5.936 +- 0.322 | 5175017 | 36 |
| wht_tern | 5130 | 65.63 +- 2.60 | 1102263 | 81.89 | 23.627 +- 1.652 | 2970690 | 43 |
| tropical | 102410 | 1810.94 +- 29.74 | 75547 | 2047.48 | 383.169 +- 3.232 | 396503 | 100 |
| dense+tropical | 202250 | 1845.41 +- 19.68 | 74823 | 2084.25 | 389.765 +- 2.931 | 389626 | 100 |

Confirmatory: training net energy per sample, ratio to the dense head (paired over rounds), one-sided test of H0 'ratio <= 1.2', Holm over 5

| Alternative | Ratio | 95% CI | p (one-sided) | p (Holm) | Confirmed (> 1.2)? |
|---|---|---|---|---|---|
| wht | 3.48 | [3.36, 3.60] | 8.02e-14 | 2.406e-13 | yes |
| dense_tern | 1.05 | [1.02, 1.08] | 1 | 1 | no |
| wht_tern | 3.82 | [3.66, 3.98] | 1.952e-13 | 3.905e-13 | yes |
| tropical | 105.33 | [101.46, 109.35] | 3.315e-19 | 1.657e-18 | yes |
| dense+tropical | 107.34 | [103.32, 111.52] | 3.786e-19 | 1.657e-18 | yes |

H1 (all five more than 1.2 times the dense head): **not supported**

Exploratory (uncorrected): inference net energy ratio to the dense head

| Alternative | Ratio | 95% CI |
|---|---|---|
| wht | 2.49 | [2.33, 2.66] |
| dense_tern | 0.86 | [0.81, 0.91] |
| wht_tern | 3.41 | [3.16, 3.69] |
| tropical | 55.47 | [52.17, 58.98] |
| dense+tropical | 56.42 | [53.06, 59.99] |
