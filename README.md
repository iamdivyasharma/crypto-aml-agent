# crypto-aml-agent

Detects illicit Bitcoin transactions with graph features and gradient boosting, explains every flag with SHAP, and hands high-risk cases to an LLM investigation agent whose reports are checked automatically for invented numbers.

**Key findings (real Elliptic data, time-based split)**

- **94% precision at a 5% analyst review budget** (XGBoost, illicit F1 0.79), in line with the dataset paper's random-forest baseline; a graph neural network scored lower (F1 0.65).
- **The model collapses after a dark-market shutdown at step 43** (F1 0.76-0.96 before, near 0 after), hidden by the headline average.
- **It is concept drift:** a label-free drift alarm and an anomaly score both missed it; **rolling retraining** raised post-break F1 from 0.02 to 0.32.
- **Every number in the LLM agent's reports is checked against tool outputs** in CI.

## Results

Elliptic Bitcoin dataset: 203,769 transactions, 234,355 edges. **Temporal split:** train on time steps 1-34 (29,894 labelled), test on 35-49 (16,670 labelled, 6.5% illicit). The final model (XGBoost, all features) was fixed before looking at test results.

| Model | Features | Illicit precision | Illicit recall | Illicit F1 | PR-AUC | Precision @ top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | local | 0.141 | 0.860 | 0.242 | 0.252 | 0.167 |
| Random forest | local | 0.726 | 0.740 | 0.733 | 0.789 | 0.920 |
| XGBoost | local | 0.726 | 0.729 | 0.728 | 0.786 | 0.896 |
| Logistic regression | local+agg | 0.183 | 0.873 | 0.302 | 0.292 | 0.356 |
| Random forest | local+agg | 0.855 | 0.733 | **0.789** | 0.798 | 0.940 |
| XGBoost | local+agg | 0.849 | 0.737 | **0.789** | **0.803** | **0.944** |
| Logistic regression | local+agg+graph | 0.185 | 0.813 | 0.302 | 0.354 | 0.422 |
| Random forest | local+agg+graph | 0.847 | 0.733 | 0.786 | 0.800 | 0.938 |
| **XGBoost (final)** | local+agg+graph | 0.849 | 0.736 | 0.788 | 0.800 | 0.942 |
| SIGN graph neural network | local+agg, 2-hop aggregated | 0.831 | 0.536 | 0.652 | 0.656 | 0.757 |

**At an analyst review budget of 5% of transactions** (threshold 0.764), the final model's flags are **94.2% precise** and catch **72.6%** of illicit transactions (F1 0.820).

**What the table shows**

- **Tree ensembles win.** Random forest and XGBoost reach illicit F1 ≈ 0.79, in line with the random-forest baseline reported in the paper that released the dataset (Weber et al., 2019). Logistic regression gets high recall but very low precision: the illicit pattern is non-linear.
- **The 72 aggregated features carry most of the gain** (F1 0.73 → 0.79). They already summarise each transaction's neighbours.
- **Hand-made graph features add nothing** (0.789 → 0.788): degree, PageRank and neighbour means repeat what the aggregated features encode. Kept in the table as a negative result.
- **The graph neural network loses to boosted trees** (F1 0.65): it is precise but misses many illicit transactions. The dataset paper's graph network (GCN) also scored below random forest. When strong neighbourhood features already exist, a GNN has little left to add.

## Failure analysis: the model breaks after time step 43

| Time step | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Illicit | 182 | 33 | 40 | 111 | 81 | 112 | 116 | 239 | 24 | 24 | 5 | 2 | 22 | 36 | 56 |
| Illicit F1 | 0.96 | 0.84 | 0.79 | 0.94 | 0.93 | 0.76 | 0.95 | 0.86 | 0.00 | 0.04 | 0.00 | 0.11 | 0.00 | 0.00 | 0.03 |

- From step 35 to 42 the model is strong (F1 0.76-0.96). From step 43 onward it detects almost nothing.
- The Elliptic authors link this to a dark-market shutdown around step 43: illicit activity after it looks different from anything in the training period.
- It is not only that positives become rare: steps 48 and 49 still have 36 and 56 illicit transactions, and F1 stays near zero. The model has learned the old patterns, not illicit behaviour in general.
- Steps 43-49 hold 169 illicit transactions, and nearly all are missed: they make up most of the roughly 290 the model misses overall. The headline F1 of 0.79 hides a model that would have failed silently in production.

The next section tests three fixes for this.

## Fixing the failure: three experiments

I tested three fixes, one for each question the failure raised. One worked; two did not, and why they did not is the main finding.

| Question | Experiment | Result |
| --- | --- | --- |
| Would we have known, without labels? | Drift alarm on the model's top-10 features (PSI vs training period, threshold calibrated on training steps) | **No.** The alarm never fired. Mean PSI rose only from 1.55 (steps 35-42) to 1.68 (steps 43-49), inside the range of normal training steps (1.22-1.94). |
| Does retraining on newer labels fix it? | Rolling retraining: before each test step, retrain on all labels so far | **Partly.** F1 from step 43: **0.024 → 0.317**. Overall test F1: **0.788 → 0.848**. Precision stays high (33 of 39 flags correct after the break) but recall is still low (33 of 169). |
| Can an anomaly score catch new patterns? | Isolation Forest given 10-30% of the same 5% review budget | **No.** Recall from step 43 fell from 0.018 to 0.006 at 10%, while overall precision dropped from 0.942 to 0.892. |

**What this means.** After step 43, illicit transactions did not *look* different: their feature distributions barely moved, and they were no more unusual than normal traffic. What changed was which transactions were illicit. This is **concept drift** (the link between features and label changed), not covariate drift (the inputs changed). Input monitoring and anomaly detection are blind to it; only new labels help, which is why rolling retraining was the one fix that worked.

**Rolling retraining by step (labels assumed available by the next step, the best case):**

| Step | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Illicit | 24 | 24 | 5 | 2 | 22 | 36 | 56 |
| F1 frozen | 0.00 | 0.04 | 0.00 | 0.11 | 0.00 | 0.00 | 0.03 |
| F1 rolling | 0.15 | 0.30 | 0.00 | 0.67 | 0.00 | 0.50 | 0.38 |

**Lessons for a production fraud system**

1. Monitor model *performance* on delayed labels (analyst decisions, chargebacks, confirmed cases), not only input drift: input drift monitors miss concept drift.
2. Make the label loop fast. Retraining helped only because new labels arrived; every week of label delay is a week of missed fraud.
3. Use analyst feedback and sampled reviews of low-score transactions to collect labels for patterns the model has stopped seeing.
4. Keep rules for fast response to newly reported patterns while the model catches up.

**Caveat:** the rolling experiment assumes labels arrive one step later, the best case. `--label-delay N` measures the cost of slower labels.

## Investigation agent

| Check (50 highest-risk test transactions) | Offline agent |
| --- | --- |
| Report passes all checks | 100% |
| Evidence matches tool outputs | 100% |
| Every number in the summary appears in a tool output | 100% |
| Risk level and action follow the policy | 100% |

The offline agent is deterministic, so 100% shows that the checks and tools work end to end; it is the baseline an LLM agent must match. **Next:** the same checks with an OpenAI model, reporting pass rate, latency and cost.

**Observation:** 49 of the 50 reports name the same top reason (`local_52`). SHAP reason codes dominated by one feature give an investigator little to work with; grouping correlated features and showing the top three would make reports more useful.

## What it does

1. **Data:** the [Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set): transactions over 49 time steps, a payment graph, and labels (illicit, licit, unknown).
2. **Features:** the dataset's 165 features plus graph features computed per time step: in/out degree, PageRank, clustering, and neighbours' feature averages. Neighbours' labels are never used, so nothing leaks from test to train.
3. **Models:** logistic regression, random forest and XGBoost on three feature sets, with class weighting for the imbalance; plus a graph neural network (SIGN): features averaged over 1- and 2-hop neighbourhoods with a sparse adjacency matrix, then an MLP. SIGN precomputes message passing, so it trains on CPU in seconds and answers a question worth asking before reaching for GraphSAGE: does deeper graph context beat hand-made graph features and gradient boosting?
4. **Temporal evaluation:** train on time steps 1-34, test on 35-49, so the model is always tested on the future. Metrics are illicit-class precision, recall, F1, PR-AUC and precision at an analyst review budget; accuracy is not reported because it is misleading at this class balance. F1 is also reported per time step to show where performance breaks down.
5. **No test-set model selection:** the final model (XGBoost on all features) was fixed before seeing test results.
6. **Explanations:** SHAP reason codes for every flagged transaction.
7. **Investigation agent:** for each high-risk transaction, an agent calls three read-only tools (`get_transaction`, `get_neighbours`, `get_step_stats`) and returns a JSON report: risk level, recommended action, evidence with its source, and a summary.
8. **Agent evaluation:** code, not another LLM, checks every report: the schema is valid, the score matches the tool, the level and action follow the policy, every piece of evidence equals the tool value it cites, and every number in the summary exists in a tool output. CI fails if the pass rate drops below 95%.
9. **API:** FastAPI endpoints to look up a transaction and run an investigation.
10. **Ethereum module:** pulls ERC-20 `Transfer` and `Approval` event logs for any address through standard JSON-RPC (`eth_getLogs`, chunked by block range, de-duplicated by transaction and log index) and turns them into behavioural features: fan-in/fan-out, pass-through share (funds leaving within N blocks of arriving), unlimited approvals and distinct spenders (the pattern wallet drainers exploit), activity span and timing.

## Run it

```bash
uv sync --all-extras
make test           # unit tests
make smoke          # whole pipeline on synthetic data (numbers meaningless)
```

**Real data:** download the three CSVs from Kaggle into `data/raw/`:

```
data/raw/elliptic_txs_features.csv
data/raw/elliptic_txs_classes.csv
data/raw/elliptic_txs_edgelist.csv
```

```bash
make run            # writes reports/results.md and artifacts/
make api            # http://localhost:8000/docs
```

**LLM agent:** by default the deterministic offline agent runs. To evaluate an OpenAI model instead:

```bash
export OPENAI_API_KEY=...  OPENAI_MODEL=<model name>
make run            # the agent table now measures the LLM
```

Compare the offline and LLM agents on the same transactions: grounding rate, latency and tokens.

**Ethereum features:** works with any Ethereum RPC URL (your own node or a provider's free tier).

```bash
export ETH_RPC_URL=https://...
python scripts/eth_features.py --addresses addrs.txt --blocks 2000 --out eth_features.csv
```

## Design decisions

- **Temporal split, not random:** fraud patterns change; a random split leaks future behaviour into training and overstates results.
- **PR-AUC and review-budget precision:** analysts can review only a small share of transactions, so what matters is how many flagged cases are real.
- **Numbers come from tools, checked by code:** the agent may explain, but it may not compute or invent figures. Grounding is verified field by field.
- **Read-only tools:** the agent cannot change anything, which removes a whole class of agent risk.

## Layout

```
src/cryptoaml/
  data.py            Elliptic loader + synthetic stand-in with the same schema
  features.py        graph features
  models.py          models, temporal split, review-budget threshold
  evaluate.py        imbalanced-classification metrics, F1 by time step
  explain.py         SHAP reason codes
  gnn.py             SIGN graph neural network (sparse multi-hop aggregation + MLP)
  drift.py           label-free drift monitor with alert threshold calibrated on training data
  rolling.py         rolling-retraining experiment vs the frozen model
  anomaly.py         Isolation Forest safety net within a fixed review budget
  ethereum/          eth_getLogs client, ERC-20 event decoding, per-address features
  agent/             tools, agent (offline + OpenAI), report schema, report checks
  api.py             FastAPI service
scripts/run_pipeline.py
scripts/eth_features.py
tests/
```

## Limitations and next steps

- Elliptic labels cover a minority of transactions; most are unknown.
- SIGN uses fixed mean aggregation; end-to-end GraphSAGE or GAT (PyTorch Geometric) can learn which neighbours matter. Worth adding only if it beats SIGN on the same split.
- Ethereum features are unlabelled here; joining them with a labelled address list (for example, publicly reported phishing addresses) would allow a second supervised model.
- Add an LLM judge for summary usefulness, checked against human ratings.
- Measure rolling retraining with realistic label delays (`--label-delay 2`, `4`).
- Drift monitoring against a recent window instead of the whole training period, and on delayed-label performance.
