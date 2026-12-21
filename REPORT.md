# Illicit Bitcoin transaction detection: analytical report

*Audience: head of financial-crime operations. Technical detail: [README](README.md).*

## Executive summary

- **The model is ready for a supervised pilot.** Reviewing the 5% of transactions it ranks highest, analysts would find illicit activity in **94 of every 100 cases** they open and catch **73% of all illicit transactions**.
- **It fails silently when criminal behaviour changes.** After a dark-market shutdown (time step 43), it caught almost nothing (F1 near 0), while the average score still looked healthy. Standard input-drift monitoring and an anomaly detector **did not raise an alarm**.
- **Only fresh labels fixed it.** Retraining every period on newly confirmed cases raised post-shutdown F1 from **0.02 to 0.32**. The speed of the analyst-feedback loop is therefore the main operational risk, not model choice.
- **Recommendation:** launch with a weekly retraining cycle on analyst decisions, track precision and recall on those decisions (not only input drift), and keep a share of reviews on randomly sampled lower-score transactions to detect new patterns early.

## Question and data

**Question:** can a model prioritise Bitcoin transactions for compliance review well enough to cut analyst workload, and will it keep working as behaviour changes?

**Data:** Elliptic Bitcoin dataset: 203,769 transactions, 234,355 payment links, 49 time steps (about two weeks each). 46,564 transactions are labelled licit or illicit by Elliptic; the rest are unknown.

**Method in one paragraph:** models trained only on steps 1–34 and tested on steps 35–49, so every result is a forecast of the future, as it would be in production. The model and feature set were fixed before the test period was examined. Performance is reported at a fixed **review budget of 5%** of transactions, the capacity constraint operations actually works with, rather than at an arbitrary threshold.

## Findings

**1. Simple, well-built models beat complex ones here.**

| Approach | Illicit F1 | Precision in top 5% |
| --- | --- | --- |
| Logistic regression | 0.30 | 0.42 |
| Graph neural network | 0.65 | 0.76 |
| **Gradient-boosted trees (chosen)** | **0.79** | **0.94** |

The graph neural network adds cost and complexity for a worse result: the dataset's aggregated neighbour features already capture what it learns from the graph.

**2. The headline average hides a production failure.** Detection was strong for 8 periods (F1 0.76–0.96), then collapsed for the last 7 (F1 0.00–0.11). The overall F1 of 0.79 is an average of a working model and a broken one.

**3. It is a change in criminal behaviour, not in the data feed.** Transaction features barely moved after the shutdown (drift index 1.55 → 1.68, within the normal range), and post-shutdown illicit transactions were no more unusual than normal ones. What changed was *which* transactions were illicit. Monitoring that watches only the inputs cannot see this.

**4. Faster labels are the lever.** Retraining each period on newly labelled cases recovered part of the loss: post-shutdown F1 0.02 → 0.32, with 33 of 39 flags correct. Recall stayed low (33 of 169 illicit transactions), so retraining is a mitigation, not a cure.

**5. Every alert ships with an explanation and a checked report.** Each flag lists the five features that pushed its score up (SHAP). An LLM agent drafts an investigation summary, and every number in it is verified by code against source data before an analyst sees it; reports that fail are blocked. With a 7B open model on a laptop GPU, 20 of 20 test reports passed all checks.

## Limitations

- **Historical, academic dataset (2019).** Patterns are older than today's typologies; results show the method, not current detection rates.
- **Labels are incomplete.** 77% of transactions are unlabelled, and "licit" means "not known to be illicit".
- **Best-case retraining.** The retraining experiment assumes labels arrive one period later; slower confirmation will reduce the gain (measurable with `--label-delay`).
- **Feature meanings are anonymised,** so explanations name features (e.g. `local_52`) rather than business concepts.

## Recommendations

| # | Action | Why | Owner |
| --- | --- | --- | --- |
| 1 | Pilot at a 5% review budget with analysts confirming every flag | 94% precision keeps wasted reviews low while labels accumulate | Operations |
| 2 | Retrain weekly on analyst decisions | The only fix that worked for behaviour change | Data science |
| 3 | Alert on precision and recall from analyst outcomes, not only input drift | Input drift missed the failure entirely | Data science + operations |
| 4 | Send 5–10% of reviews to randomly sampled lower-score transactions | Finds new patterns the model has stopped seeing, and gives an unbiased estimate of what is being missed | Operations |
| 5 | Keep rules for newly reported typologies | Rules react in hours; retraining needs labelled examples first | Compliance |

**Decision needed:** approve a 3-month pilot with weekly retraining and the monitoring in recommendations 3 and 4, reviewed against a pre-agreed target (e.g. precision ≥ 85% and recall ≥ 60% on analyst-confirmed cases).
