# crypto-aml-agent

Detects illicit Bitcoin transactions with graph features and gradient boosting, explains every flag with SHAP, and hands high-risk cases to an LLM investigation agent whose reports are checked automatically for invented numbers.

**Key findings (real Elliptic data, time-based split)** · business version: [REPORT.md](REPORT.md)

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

Each report is checked by code against the tool outputs (no LLM judge): valid schema, score copied, level and action follow the policy, every evidence value equals the tool value it cites, and every number in the summary appears in a tool output. The same 50 highest-risk test transactions are used for every agent.

Scored with checker v3 (see "Auditing the checker" below). Prompt v2 was run on the first 20 of the same 50 transactions.

| Agent | Passes all checks | Evidence items correct | Reports with all evidence grounded | Claim sentences match their values | Summary numbers grounded | Valid JSON | Latency per report |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Offline baseline (rule-based) | 100% | 100% | 100% | 100% | 100% | 100% | <0.01 s |
| Qwen2.5 3B (4-bit, Ollama, RTX 3050 laptop GPU), prompt v1 | 8% (4/50) | 41% (43/105) | 12% | 80% | 94% | 94% | 22 s |
| Qwen2.5 3B, prompt v2 | **15% (3/20)** | **81% (65/80)** | **45%** | 65% | 55% | 100% (12 of 20 after the repair turn) | 10.7 s |
| Qwen2.5-Coder 7B (Ollama), prompt v2 | **invalid run:** 0 tool calls in 20 reports (see below) | | | | | | 20.9 s |
| **Qwen2.5 7B (4-bit, Ollama, same laptop), prompt v2** | **100% (20/20)** | **100% (80/80)** | **100%** | **100%** | **100%** | 100% (0 repairs) | 37.4 s |
| Gemma 4 12B (Ollama, same laptop), prompt v2 | 100% (5/5, stopped early) | 100% (20/20) | 100% | 100% | 100% | 100% | 341 s |
| Llama 3.2 3B (4-bit, Ollama), prompt v2 | 0% (0/5, stopped early) | 0 | 0% | | 0% | 0% (no valid report) | ~30 s |

**Error analysis of the v1 run (105 evidence items in 47 valid reports):**

| Cause | Items | What happened |
| --- | --- | --- |
| Number inside `top_reasons`, no way to address it | 28 (27%) | e.g. `"field": "top_reasons"` or `"feature values"` with the right value |
| Number inside `neighbours`, no way to address it | 21 (20%) | e.g. a neighbour's `risk_score` cited from `get_neighbours`, which has no top-level `risk_score` |
| Wrong tool named | 12 (11%) | e.g. `nbr_mean_local_4` (from `get_transaction`) cited as `get_neighbours` |
| Invented field name or non-numeric value | 4 (4%) | e.g. `"-0.4883, -0.6942, -0.1887"` as one value |
| Addressable | 40 (38%) | of which some still carried the wrong value |

Also: 3 reports were invalid JSON, only 4 of 47 used `get_step_stats` evidence, and several summaries contained reasoning errors that no code check catches: guessing what an anonymised feature means (*"local_52 ... the 52nd minute of the transaction"*), wrong comparisons (*"a neighbour with an even higher risk score"* for 0.9963 vs 1.0), and calling a low-risk neighbour evidence of laundering.

**Conclusion:** most failures were a specification problem, not invented facts: the prompt never said how to point at a number inside a list, and the tool descriptions never said which fields each tool returns. The remaining semantic errors need an LLM judge checked against human labels.

**Fixes in prompt v2** (`src/cryptoaml/agent/agent.py`): evidence `field` is a path (`top_reasons[0].value`, `neighbours[0].risk_score`), the four required evidence items are listed, tool descriptions list every returned field, explicit rules against guessing feature meanings and on comparisons, one automatic repair turn when the JSON is invalid, and tools that answer bad arguments (the 3B model once asked for `time_step="latest"`) with an error the model can correct instead of crashing the run.

A first v2 run showed the addressing problem was fixed but exposed two new ones, both fixed: the 3B model often broke the output format (evidence without `value`, a number as the summary), so the repair turn now asks the server for JSON matching the report schema (structured outputs) with tools switched off; and `get_step_stats` returned zeros for a time step that does not exist, which the model then cited, so unknown steps are now an error. Lesson: a tool that answers bad input with plausible defaults is a grounding bug, even when every number is "copied exactly". The checker now accepts paths but still requires the exact value at that path; `scripts/recheck_reports.py` scores old reports under both rules, so the effect of the checker change and of the prompt change can be separated.

**What prompt v2 fixed, and what it did not.** Evidence that pointed at non-existent fields or
the wrong tool fell from 47 of 105 items to **zero**, and 81% of evidence values are now exactly
right. What remains is the 3B model misreading numbers: in 9 of 20 reports it writes "2 of the
neighbours are high risk" when the tool says 1, or a share such as "10%" or "20.3%" when the tool
says 7.79%. v2 summaries are longer and state more numbers, so more of them contain one of these
errors (summaries fully grounded: 94% in v1, 55% in v2).

**Model size, not system design, was the remaining limit.** With the same prompt, tools and
checker, Qwen2.5 7B passed all 20 reports: every one of the 80 evidence values was exact, every
report used exactly 3 tool calls with no tool errors, and none needed the repair turn. The 3B
model's misread counts and shares disappeared. Right-sizing on a 6 GB laptop GPU (RTX 3050):

| Model (4-bit) | Pass | Time per report | Verdict |
| --- | --- | --- | --- |
| Llama 3.2 3B | 0/5 | ~30 s | cannot produce the report format |
| Qwen2.5 3B | 3/20 | 10.7 s | fast but wrong in 85% of reports |
| **Qwen2.5 7B** | **20/20** | **37.4 s** | **smallest model that does the job** |
| Gemma 4 12B | 5/5 | 341 s | no quality gain; does not fit in 6 GB of GPU memory, so Ollama runs part of it on the CPU and it is 9x slower |

The 12B and Llama runs were stopped after 5 reports, so their pass rates are indicative only.
Next: give the tools pre-computed fields (counts, percentages) and check whether that lets the
3B model reach the 7B's accuracy at 3.5x the speed.

**A failed comparison that taught more than a passing one.** Qwen2.5-Coder 7B, run through Ollama
on the same 20 transactions, made **zero tool calls**: its replies came back as plain text rather
than structured tool calls, so it never read any data. The repair turn then asked for a schema-valid
report with tools switched off, and the model produced 20 well-formatted guesses (78 of 80 evidence
values wrong). Two fixes: a report written without any tool call is now rejected, never repaired;
and `run_agent.py` runs a preflight (one forced tool call) and refuses to benchmark a model/server
pair that cannot call tools. Model comparisons now start with a capability check. The raw reports
stay in `reports/agent/qwen2.5-coder_7b-v2` as the record of this failure.

### Auditing the checker

The checker is code, and code has bugs. Reading reports by hand found two kinds:

| Version | Change | Found by |
| --- | --- | --- |
| v1 | Original rules | |
| v2 | **Too strict, fixed:** digits inside feature names (`local_52`) counted as claimed numbers; percentages ("7.79%" for 0.0779) and the documented 0.8 threshold rejected; a top reason cited by path (`top_reasons[0].value`, exactly as the v2 prompt asks) did not count as citing it | v2 reports failing although they followed the prompt |
| v3 | **Too lenient, fixed:** an evidence item passed if its value was right even when its sentence contradicted it ("2 of the neighbours are high risk" with value 1) | v2 reports passing with visibly wrong sentences |

| Run | Checker v1 | v2 | v3 |
| --- | --- | --- | --- |
| Qwen2.5 3B, prompt v1 (50 reports) | 5 pass | 6 | 4 |
| Qwen2.5 3B, prompt v2 (20 reports) | 0 pass | 7 | 3 |
| Qwen2.5 7B, prompt v2 (20 reports) | 1 pass | 20 | 20 |

`scripts/recheck_reports.py` rescores any saved run under all three versions. Lesson: when the
output contract changes, change the evaluator in the same commit, and audit it against real
outputs in both directions; a checker that is too lenient is worse than one that is too strict,
because nobody investigates a pass.

### Self-improving agent: learning from code-scored reports

The 7B model passes 20/20 but is 3.5x slower than the 3B. Can the 3B learn to write reports that
pass, from its own scored attempts, with no human labels? (`src/cryptoaml/learning/`,
`notebooks/kaggle_learning_loop.ipynb`, one Kaggle T4.)

```mermaid
flowchart LR
  E[Episodes: frozen tool outputs] --> S[Sample reports: student 3B x6, teacher 7B x2]
  S --> R[Reward = checker v3, code only]
  R --> F[SFT on passing reports]
  F --> P[Sample the SFT model]
  P --> D[DPO on pass vs fail pairs]
  D --> G{Gate: more held-out passes, no check worse}
  G -- yes --> M[Promote]
  G -- no --> K[Keep current model]
```

| Design choice | Why |
| --- | --- |
| Episodes freeze the three tool outputs | Every model already called the tools correctly; all failures were in the written report. Freezing makes runs reproducible and lets scoring run on a GPU box without the dataset |
| Reward is the checker, not an LLM judge | Verifiable: a report passes only if every number, level, action and claim matches the tool outputs. Pass = 1.0; a failure scores below 0.5 by the share of checks it passes, so near-misses rank above garbage |
| SFT data = passing reports, the student's own first | Rejection sampling keeps text the model can already produce; teacher reports fill transactions the student never got right |
| DPO pairs from the SFT model's own failures | On-policy: the pairs show the model the mistakes it actually makes now. Near-misses first (e.g. a misread count), since they differ from a pass in one detail |
| DPO loss written by hand (`train.py`) | `-log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))`, reference = SFT model with the new adapter switched off |
| Separate splits, fixed before training | Train: 300 new transactions (50% high, 25% medium, 25% low risk). Held out: the same 20 used for every model above, plus 30 dev |
| Promotion gate | Promote only if the candidate passes more held-out reports and no single check drops by more than one report, so a model cannot trade one rule for another |

**Status:** pipeline built and tested on CPU (scoring from frozen episodes matches the live checker on 50/50 reports; data building and the promotion gate are unit-tested). The GPU run (sampling, SFT, DPO, held-out evaluation) has not been run yet; `notebooks/kaggle_learning_loop.ipynb` runs it end to end on one T4.

**Observation:** 49 of the 50 offline reports name the same top reason (`local_52`). SHAP reason codes dominated by one feature give an investigator little to work with; grouping correlated features and showing the top three would make reports more useful.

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

**API in Docker** (after a pipeline run has written `artifacts/`):

```bash
docker build -t crypto-aml-agent .
docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" crypto-aml-agent   # then GET /transactions/<id>
```

**Experiment tracking:** `pip install -e ".[track]"`, then `MLFLOW_TRACKING_URI=sqlite:///mlflow.db python scripts/run_pipeline.py --raw-dir data/raw --track` logs parameters, every model's F1 and PR-AUC, the review-budget metrics and the report files; compare runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.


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

**LLM agent:** by default the deterministic offline agent runs. Any OpenAI-compatible model works, including local models through Ollama or LM Studio. After one `make run` (which writes `artifacts/`), evaluate just the agent in minutes:

```bash
# local model with Ollama (Windows: use `set` instead of `export`)
export OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama OPENAI_MODEL=qwen2.5:3b-instruct-q4_K_M
uv run python scripts/run_agent.py --prompt v2          # -> reports/agent/<model>-v2/
uv run python scripts/recheck_reports.py reports/agent/<model>-v2/sample_reports.jsonl
```

Each report row in `sample_reports.jsonl` carries its checks and a label per evidence item (`ok`, `value_mismatch`, `wrong_tool`, `bad_path`), so failures can be counted by cause.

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
  agent/             tools, agent (offline + any OpenAI-compatible model), report schema, checks, runner
  api.py             FastAPI service
scripts/run_pipeline.py
scripts/eth_features.py
scripts/run_agent.py
scripts/recheck_reports.py
tests/
```

## Limitations and next steps

- Elliptic labels cover a minority of transactions; most are unknown.
- SIGN uses fixed mean aggregation; end-to-end GraphSAGE or GAT (PyTorch Geometric) can learn which neighbours matter. Worth adding only if it beats SIGN on the same split.
- Ethereum features are unlabelled here; joining them with a labelled address list (for example, publicly reported phishing addresses) would allow a second supervised model.
- Add an LLM judge for summary usefulness, checked against human ratings.
- Measure rolling retraining with realistic label delays (`--label-delay 2`, `4`).
- Drift monitoring against a recent window instead of the whole training period, and on delayed-label performance.
