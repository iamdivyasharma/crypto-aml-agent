# Results (elliptic data)



Temporal split: train on time steps 1-34 (29,894 labelled), test on 35-49 (16,670 labelled).

## Models (threshold 0.5)

| Model | Features | Illicit precision | Illicit recall | Illicit F1 | PR-AUC | Precision @ top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | local | 0.141 | 0.860 | 0.242 | 0.252 | 0.167 |
| random_forest | local | 0.726 | 0.740 | 0.733 | 0.789 | 0.920 |
| xgboost | local | 0.726 | 0.729 | 0.728 | 0.786 | 0.896 |
| logistic_regression | local+agg | 0.183 | 0.873 | 0.302 | 0.292 | 0.356 |
| random_forest | local+agg | 0.855 | 0.733 | 0.789 | 0.798 | 0.940 |
| xgboost | local+agg | 0.849 | 0.737 | 0.789 | 0.803 | 0.944 |
| logistic_regression | local+agg+graph | 0.185 | 0.813 | 0.302 | 0.354 | 0.422 |
| random_forest | local+agg+graph | 0.847 | 0.733 | 0.786 | 0.800 | 0.938 |
| xgboost | local+agg+graph | 0.849 | 0.736 | 0.788 | 0.800 | 0.942 |
| sign_gnn_mlp | local+agg, 2-hop aggregated | 0.831 | 0.536 | 0.652 | 0.656 | 0.757 |

## Final model at an analyst review budget (5% of test transactions)

Precision 0.942, recall 0.726, F1 0.820 at threshold 0.764.

## Illicit F1 by test time step

| Time step | Labelled | Illicit | F1 |
| --- | --- | --- | --- |
| 35 | 1341 | 182 | 0.965 |
| 36 | 1708 | 33 | 0.835 |
| 37 | 498 | 40 | 0.794 |
| 38 | 756 | 111 | 0.940 |
| 39 | 1183 | 81 | 0.927 |
| 40 | 1211 | 112 | 0.758 |
| 41 | 1132 | 116 | 0.948 |
| 42 | 2154 | 239 | 0.863 |
| 43 | 1370 | 24 | 0.000 |
| 44 | 1591 | 24 | 0.039 |
| 45 | 1221 | 5 | 0.000 |
| 46 | 712 | 2 | 0.111 |
| 47 | 846 | 22 | 0.000 |
| 48 | 471 | 36 | 0.000 |
| 49 | 476 | 56 | 0.030 |

## Investigation agent (offline, 50 top-risk test transactions)

| Check | Pass rate |
| --- | --- |
| pass | 100.0% |
| schema valid | 100.0% |
| score match | 100.0% |
| level consistent | 100.0% |
| action consistent | 100.0% |
| evidence grounded | 100.0% |
| cites top reason | 100.0% |
| summary numbers grounded | 100.0% |

Mean latency 0.01 s; mean tool calls 3.0; tokens in/out 0/0.
