# Main results

Winners are **bold** only where the difference to the runner-up passes the seed rule (3-seed sign+2*std seed rule: a heuristic, not a test).
Study A and Study B are reported separately; no ranking is compared across the two studies.

## Study A — MLP width study (CIFAR-5m)

### mlp128

| optimizer | final val loss (mean±std) | token speedup | FLOP speedup | LR basin (factors of 2) | failed runs (non-finite or > 0.5 above best) |
| --- | --- | --- | --- | --- | --- |
| AdamW | 0.8881 ± 0.0062 | [0.92, 1.08] | [0.92, 1.08] | 1.00 | 0.0% |
| Muon | 0.8073 ± 0.0068 | [1.76, 2.16]† | [0.50, 0.61]† | 0.00 | 0.0% |
| Moonlight | 0.8201 ± 0.0036 | [1.64, 1.89] | [0.47, 0.54] | 1.00 | 0.0% |
| **MuonAll** | 0.7925 ± 0.0043 | [2.06, 2.43]† | [0.59, 0.69]† | 0.00 | 4.8% |
| Lion-Muon | 0.8590 ± 0.0054 | [1.15, 1.36] | [0.77, 0.90] | 1.00 | 0.0% |
| Manifold Muon | 0.9139 ± 0.0045 | [0.75, 0.85] | [0.03, 0.03] | 1.00 | 0.0% |

### mlp256

| optimizer | final val loss (mean±std) | token speedup | FLOP speedup | LR basin (factors of 2) | failed runs (non-finite or > 0.5 above best) |
| --- | --- | --- | --- | --- | --- |
| AdamW | 0.8193 ± 0.0018 | [0.99, 1.04] | [0.99, 1.04] | 0.00 | 0.0% |
| Muon | 0.7227 ± 0.0021 | [2.17, 2.33]† | [0.36, 0.38]† | 1.00 | 0.0% |
| Moonlight | 0.7247 ± 0.0038 | [2.09, 2.30]† | [0.34, 0.38]† | 0.00 | 0.0% |
| **MuonAll** | 0.7120 ± 0.0025 | [2.37, 2.58]† | [0.39, 0.42]† | 0.00 | 4.8% |
| Lion-Muon | 0.7317 ± 0.0042 | [1.98, 2.20]† | [0.98, 1.09]† | —‡ | 0.0% |
| Manifold Muon | 0.8513 ± 0.0043 | [0.76, 0.83] | [0.01, 0.01] | 0.00 | 0.0% |

### mlp512

| optimizer | final val loss (mean±std) | token speedup | FLOP speedup | LR basin (factors of 2) | failed runs (non-finite or > 0.5 above best) |
| --- | --- | --- | --- | --- | --- |
| AdamW | 0.7831 ± 0.0041 | [0.96, 1.04] | [0.96, 1.04] | 0.00 | 0.0% |
| Muon | 0.6761 ± 0.0034 | [2.28, 2.47]† | [0.20, 0.22]† | 0.00 | 0.0% |
| Moonlight | 0.6667 ± 0.0049 | [2.41, 2.71]† | [0.21, 0.24]† | 0.00 | 0.0% |
| MuonAll | 0.6583 ± 0.0047 | [2.59, 2.88]† | [0.23, 0.25]† | 0.00 | 4.2% |
| Lion-Muon | 0.6835 ± 0.0053 | [2.08, 2.33]† | [0.67, 0.75]† | —‡ | 2.8% |
| Manifold Muon | 0.7925 ± 0.0045 | [0.89, 0.97] | [0.01, 0.01] | 0.00 | 0.0% |

## Study B — dense vs MoE transformer (FineWeb-Edu)

### dense

| optimizer | final val loss (mean±std) | token speedup | FLOP speedup | LR basin (factors of 2) | failed runs (non-finite or > 0.5 above best) |
| --- | --- | --- | --- | --- | --- |
| AdamW | 3.9483 ± 0.0092 | [1.00, 1.16] | [1.00, 1.16] | 0.00 | 10.5% |
| Muon | 3.8711 ± 0.0038 | [1.33, 1.48] | [1.28, 1.43] | 3.00 | 0.0% |
| Moonlight | 3.8738 ± 0.0020 | [1.32, 1.45] | [1.28, 1.40] | 1.00 | 11.1% |
| MuonAll | 3.8961 ± 0.0061 | [1.20, 1.36] | [1.14, 1.30] | 2.00 | 0.0% |
| Lion-Muon | 3.8840 ± 0.0035 | [1.26, 1.41] | [1.26, 1.40] | 2.00 | 5.9% |
| Manifold Muon | 4.0016 ± 0.0017 | [0.85, 0.96] | [0.61, 0.68] | 1.00 | 17.6% |

### moe

| optimizer | final val loss (mean±std) | token speedup | FLOP speedup | LR basin (factors of 2) | failed runs (non-finite or > 0.5 above best) |
| --- | --- | --- | --- | --- | --- |
| AdamW | 3.8860 ± 0.0178 | [0.93, 1.16] | [0.93, 1.16] | 1.00 | 13.3% |
| Muon | 3.7609 ± 0.0097 | [1.46, 1.75] | [1.33, 1.59] | 2.00 | 0.0% |
| Moonlight | 3.7530 ± 0.0059 | [1.53, 1.78] | [1.39, 1.62] | 1.00 | 12.5% |
| MuonAll | 3.8084 ± 0.0060 | [1.24, 1.45] | [1.12, 1.31] | 2.00 | 0.0% |
| Lion-Muon | 3.7782 ± 0.0069 | [1.38, 1.62] | [1.35, 1.59] | 0.00 | 11.8% |
| Manifold Muon | 3.9808 ± 0.0095 | [0.73, 0.88] | [0.35, 0.42] | 1.00 | 13.3% |

† Extrapolated: for at least one (AdamW curve seed, optimizer seed) pair the AdamW-equivalent data exceeds the largest measured AdamW budget (2×), so the speedup is read off the fitted curve beyond the data.

‡ Not measured: no learning-rate sweep exists at the accepted configuration: a hyperparameter tuned later in the pass changed afterwards.


Edge rule fired 0 time(s); 19 extra edge trial(s) run.
  edge trials — dense/adamw: 1
  edge trials — dense/lionmuon: 2
  edge trials — dense/manifold: 2
  edge trials — dense/moonlight: 1
  edge trials — mlp128/manifold: 2
  edge trials — mlp256/manifold: 4
  edge trials — mlp512/manifold: 4
  edge trials — moe/lionmuon: 2
  edge trials — moe/moonlight: 1
