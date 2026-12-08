# Task 13I - Training Matrix Report

Generated UTC: 2026-12-07T07:37:43.381894+00:00

## Status

- Mandatory P1/P2 runs: 23
- Completed or early-stopped: 23
- Failed: 0
- Budget-stopped: 0
- Pending: 0
- Runs with multiple attempts: T11-CNN-M
- Test used: no
- Max wall-clock budget: 30.0 h
- Planned conservative upper bound: 15.2385 h
- Observed run wall time: 4.4905 h

## Runs

| Run | Family | Scope | Fold | Status | Attempts | Epochs | Best epoch | Val AP | Val ROC-AUC | Val F1 | Wall h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T11-MLP-M | MLP | global_train |  | early_stopped | 1 | 9 | 1 | 0.114873 | 0.814583 | 0.201647 | 0.037489 |
| T11-CNN-M | CNN | global_train |  | early_stopped | 2 | 11 | 3 | 0.133344 | 0.835880 | 0.218095 | 0.404959 |
| T11-MLP-SPAT-B1 | MLP | fold_B1_train | B1 | early_stopped | 1 | 14 | 6 | 0.135043 | 0.834876 | 0.221011 | 0.023627 |
| T11-MLP-SPAT-B2 | MLP | fold_B2_train | B2 | early_stopped | 1 | 9 | 1 | 0.131964 | 0.831955 | 0.221567 | 0.009603 |
| T11-MLP-SPAT-B3 | MLP | fold_B3_train | B3 | early_stopped | 1 | 11 | 3 | 0.100918 | 0.782863 | 0.186716 | 0.011301 |
| T11-MLP-SPAT-B4 | MLP | fold_B4_train | B4 | early_stopped | 1 | 10 | 2 | 0.110514 | 0.804869 | 0.196739 | 0.019995 |
| T11-CNN-SPAT-B1 | CNN | fold_B1_train | B1 | early_stopped | 1 | 10 | 2 | 0.162257 | 0.864389 | 0.241455 | 0.199843 |
| T11-CNN-SPAT-B2 | CNN | fold_B2_train | B2 | early_stopped | 1 | 12 | 4 | 0.156121 | 0.845046 | 0.239849 | 0.101005 |
| T11-CNN-SPAT-B3 | CNN | fold_B3_train | B3 | early_stopped | 1 | 11 | 3 | 0.110050 | 0.798439 | 0.194840 | 0.092490 |
| T11-CNN-SPAT-B4 | CNN | fold_B4_train | B4 | early_stopped | 1 | 9 | 1 | 0.110092 | 0.817763 | 0.206208 | 0.182320 |
| T11-MLP-S | MLP | global_train |  | early_stopped | 1 | 10 | 2 | 0.116212 | 0.815181 | 0.202713 | 0.042584 |
| T11-MLP-D | MLP | global_train |  | early_stopped | 1 | 9 | 1 | 0.114598 | 0.814310 | 0.201220 | 0.040844 |
| T11-CNN-S | CNN | global_train |  | early_stopped | 1 | 11 | 3 | 0.134794 | 0.839281 | 0.218241 | 0.414390 |
| T11-CNN-M-CENTER | CNN | global_train |  | early_stopped | 1 | 11 | 3 | 0.115502 | 0.813420 | 0.203667 | 0.432052 |
| T11-CNN-M-NOMASK | CNN | global_train |  | early_stopped | 1 | 11 | 3 | 0.131136 | 0.835888 | 0.221399 | 0.383134 |
| T11-MLP-M-LR3E4 | MLP | global_train |  | early_stopped | 1 | 11 | 3 | 0.114380 | 0.815058 | 0.203080 | 0.049026 |
| T11-MLP-M-LR3E3 | MLP | global_train |  | early_stopped | 1 | 9 | 1 | 0.115541 | 0.815254 | 0.201870 | 0.037578 |
| T11-CNN-M-LR3E4 | CNN | global_train |  | early_stopped | 1 | 10 | 2 | 0.128021 | 0.832459 | 0.215839 | 0.376124 |
| T11-CNN-M-LR3E3 | CNN | global_train |  | early_stopped | 1 | 17 | 9 | 0.136782 | 0.817979 | 0.217401 | 0.629924 |
| T11-MLP-STAB-S43 | MLP | global_train |  | early_stopped | 1 | 10 | 2 | 0.115819 | 0.815544 | 0.202073 | 0.040880 |
| T11-MLP-STAB-S44 | MLP | global_train |  | early_stopped | 1 | 10 | 2 | 0.115330 | 0.814958 | 0.201511 | 0.040696 |
| T11-CNN-STAB-S43 | CNN | global_train |  | early_stopped | 1 | 11 | 3 | 0.129714 | 0.836090 | 0.224723 | 0.406427 |
| T11-CNN-STAB-S44 | CNN | global_train |  | early_stopped | 1 | 14 | 6 | 0.127257 | 0.831570 | 0.212639 | 0.514211 |

## Spatial Summary

- MLP fold AP: [0.13504252860087182, 0.1319639824060304, 0.10091792850697208, 0.11051410869782208]
- CNN fold AP: [0.1622566292226937, 0.15612069153388786, 0.1100500892183554, 0.11009227876461052]
- MLP mean AP: 0.11960963705292409
- CNN mean AP: 0.13462992218488687
- Paired CNN-minus-MLP differences: [0.02721410062182189, 0.024156709127857445, 0.009132160711383328, -0.00042182993321156215]

## Seed Stability

- MLP seeds 42/43/44: {'count': 3, 'mean': 0.11534077510372319, 'sd': 0.0003861730048608573, 'min': 0.11487335619094943, 'max': 0.11581909456503821, 'range': 0.0009457383740887754}
- CNN seeds 42/43/44: {'count': 3, 'mean': 0.13010488656557156, 'sd': 0.0025004554928358532, 'min': 0.12725680708941678, 'max': 0.1333440706451846, 'range': 0.00608726355576783}
- Seed 42 remains the reference seed; no retrospective seed selection was performed.

## Protocol Notes

- Task 13I performs validation-only training for the mandatory P1/P2 matrix.
- The test split is sealed and was not used for labels, metrics, predictions, threshold selection, or model selection.
- AP is the primary metric and treats tied scores as one threshold group.
- ROC-AUC, Brier score, log loss, F1, precision, recall, sensitivity, PPV, and confusion counts are secondary diagnostics.
- Spatial folds use Task 10F protocol C, four primary blocks, buffer 6, fold-specific MLP/spatial scalers, and fold-specific positive weights.
- Task 10F `validation_sample_index` was used for validation; the train index was never substituted for validation.
- Test-fold indices were not accessed.
- Runs with more than one attempt indicate an interrupted prior attempt; only the final completed or early-stopped result is included in the reported metrics.
- No data, labels, masks, splits, folds, dependencies, or earlier artifacts were modified.

## Artifacts

- `preflight.json`
- `matrix_state.json`
- `matrix_results.json`
- `run_status.csv` / `run_status.json`
- `resource_runtime_summary.json`
- `execution.log`
- `runs/<run_id>/result.json`, `history.json`, `best.pt`, `last.pt`, `run.log`
- `checksums.sha256`

