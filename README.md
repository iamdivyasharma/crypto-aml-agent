# crypto-aml-agent

Detects illicit Bitcoin transactions with graph features and gradient boosting, explains every flag with SHAP, and hands high-risk cases to an LLM investigation agent whose reports are checked automatically for invented numbers.

## Results

> Run `make run` on the real Elliptic data, then paste the tables from `reports/results.md` here.
> Until then this section is empty on purpose: every number in this README must come from a run.

| Model | Features | Illicit F1 | PR-AUC | Precision @ top 5% |
| --- | --- | --- | --- | --- |
| xgboost | local+agg+graph | _run me_ | _run me_ | _run me_ |
| sign_gnn_mlp (graph neural network) | local+agg, 2-hop aggregated | _run me_ | _run me_ | _run me_ |

| Agent check (top-risk test transactions) | Pass rate |
| --- | --- |
| Evidence grounded in tool outputs | _run me_ |
| Summary numbers grounded | _run me_ |
| Risk level and action consistent | _run me_ |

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
- Add drift monitoring on score distributions per time step.
