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

## Drift monitor (label-free)

Mean PSI of the model's top 10 features vs the training period. Alert threshold 1.938, calibrated on training steps (leave-one-out mean + 3 sd).

First alert: step None. Known break: step 43. False alarms before the break: 0.

| Time step | Transactions | Feature PSI | Flag rate | Alert |
| --- | --- | --- | --- | --- |
| 35 | 5507 | 1.546 | 8.5% |  |
| 36 | 6393 | 1.561 | 5.4% |  |
| 37 | 3306 | 1.668 | 4.4% |  |
| 38 | 2891 | 1.448 | 10.6% |  |
| 39 | 2760 | 1.482 | 10.9% |  |
| 40 | 4481 | 1.464 | 7.5% |  |
| 41 | 5342 | 1.638 | 10.1% |  |
| 42 | 7140 | 1.578 | 9.2% |  |
| 43 | 5063 | 1.707 | 3.7% |  |
| 44 | 4975 | 1.675 | 6.9% |  |
| 45 | 5598 | 1.648 | 5.9% |  |
| 46 | 3519 | 1.706 | 6.9% |  |
| 47 | 5121 | 1.671 | 5.7% |  |
| 48 | 2954 | 1.693 | 5.9% |  |
| 49 | 2454 | 1.626 | 7.3% |  |

## Rolling retraining (label delay 0 steps)

Illicit F1 over all test steps: frozen 0.788, rolling 0.848. From step 43: frozen 0.024, rolling 0.317.

| Time step | Illicit | F1 frozen | F1 rolling |
| --- | --- | --- | --- |
| 35 | 182 | 0.965 | 0.965 |
| 36 | 33 | 0.835 | 0.930 |
| 37 | 40 | 0.794 | 0.776 |
| 38 | 111 | 0.940 | 0.948 |
| 39 | 81 | 0.927 | 0.968 |
| 40 | 112 | 0.758 | 0.792 |
| 41 | 116 | 0.948 | 0.941 |
| 42 | 239 | 0.863 | 0.882 |
| 43 | 24 | 0.000 | 0.154 |
| 44 | 24 | 0.039 | 0.303 |
| 45 | 5 | 0.000 | 0.000 |
| 46 | 2 | 0.111 | 0.667 |
| 47 | 22 | 0.000 | 0.000 |
| 48 | 36 | 0.000 | 0.500 |
| 49 | 56 | 0.030 | 0.377 |

## Anomaly safety net (fixed budget: 5% of test transactions)

Share of the review budget given to the most anomalous transactions the classifier did not flag.

| Anomaly share | Recall before break | Recall after break | Precision before | Precision after | Precision all |
| --- | --- | --- | --- | --- | --- |
| 0% | 0.857 | 0.018 | 0.969 | 0.115 | 0.942 |
| 10% | 0.813 | 0.006 | 0.936 | 0.025 | 0.892 |
| 20% | 0.724 | 0.006 | 0.864 | 0.015 | 0.795 |
| 30% | 0.637 | 0.000 | 0.797 | 0.000 | 0.698 |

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

Mean latency 0.00 s; mean tool calls 3.0; tokens in/out 0/0.
