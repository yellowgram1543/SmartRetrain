# SmartRetrain Studio

SmartRetrain Studio turns the SmartRetrain research pipeline into a self-service platform. The original dashboard walks through one fixed experiment on the FreshRetail sample. Studio lets any team bring its own tabular data and run the whole lifecycle from a console. The workflow is modelled on managed ML platforms such as Amazon SageMaker:

| Console area | What you do there | SmartRetrain engine underneath |
|---|---|---|
| **Datasets** | Upload any CSV (≤ 16 MB). Studio infers each column's type and suggests the target, timestamp, IDs and features; you confirm. | New schema inference (`src/studio/schema.py`) |
| **Training jobs** | Choose an algorithm (Random Forest, Gradient Boosting, Logistic Regression), hyperparameters and an instance type. Jobs run asynchronously and show live logs, metrics, confusion matrix, feature importance, runtime, peak RAM and proxy cost. | `profile_execution`, `estimate_proxy_cost`, `persist_snapshot` (SHA-256) |
| **Model registry** | Every job registers a versioned, content-addressed model package with lineage (dataset → job → parent version). A reviewer approves or rejects it; only approved versions can be deployed. | Artifact integrity (`read_model_artifact`) |
| **Endpoints** | Deploy an approved version. Invoke it in real time with JSON (`/invocations`) or score a whole CSV batch and download the predictions. Switch versions or roll back with one click. | New runtime (`src/studio/endpoints.py`) |
| **Monitoring** | Upload production batches as they arrive, with outcome labels when known. Each batch gets per-feature PSI against reference-locked bins and a KS test, F1 decay against the serving model's baseline, and a decision from the cost-aware policy gate. If retraining is approved (and auto-retrain is on), Studio retrains on the original data plus the labelled batches. The quality gate (ΔF1 ≥ +0.03, recall ≥ 0.75 on the newest data) then decides promotion. | `calculate_psi`, `calculate_ks`, `evaluate_batch_performance`, `evaluate_retraining_policy`, `advance_policy_state`, `evaluate_candidate_quality_gate` |

Three workflow features sit on top:

- **Compare algorithms (one time, cost shown first).** Pick a dataset and two or three algorithms. Studio shows the estimated training time and cost *before* anything runs: it learns per-row speed from this installation's completed jobs, with a conservative default at first. It then trains each algorithm once on the same split and highlights the best value in each column. It recommends the best test F1 among the candidates that meet the recall floor. **Choose** approves that version and rejects the others. Every later retrain reuses only the chosen algorithm, so the comparison cost is paid once.
- **Create a yes/no target from a number column.** For example, `late = Yes when delivery_minutes > 45`, or `stockout = Yes when stock < reorder_level` (comparing with another column). A live preview shows the Yes/No split and warns when one side is empty or under 5%. The number column is removed from the features automatically, because otherwise the model would just copy the answer. Production batches that contain the number are labelled with the same rule.
- **Retrain… with confirmation.** Before anything runs, the endpoint's retrain dialog shows:
  - whether the policy gate currently recommends retraining;
  - the algorithm (the current one by default, and you can change it, with a warning);
  - how many rows come from the original dataset and from labelled batches;
  - the held-out rows used by the quality gate;
  - the estimated time and cost.

  With **Automatic retraining** turned off in the endpoint's policy, the gate only recommends, and a person decides after reading the analytics. Either way, the quality gate decides whether the new version replaces the old one.

The engines are reused unchanged. Studio only generalises the parts that were tied to the FreshRetail schema: drift is computed for **every** configured feature, numeric (quantile bins) or categorical (category frequencies), instead of a fixed list.

## Run it

```bash
# backend (one worker, as before)
pip install -r requirements.txt
uvicorn src.api.main:app --port 8000

# frontend
cd frontend && npm install && npm run dev      # http://localhost:5173
```

- `http://localhost:5173/#/` opens the **Studio console** (new default).
- `http://localhost:5173/#/demo/overview` opens the original **guided demo**, unchanged. Its sidebar links back to Studio.
- `http://localhost:8000/docs` is the interactive API reference (also linked from the console's top bar).

Studio keeps its state in `studio_store/` (git-ignored). You can change the location with `SMARTRETRAIN_STUDIO_DIR`. Delete the folder to start fresh.

## Try it in five minutes

0. For the number-to-yes/no flow, upload `food-delivery-time/training.csv` and choose *Create yes/no from a number column*: `delivery_minutes`, more than, 45, name `late`.
1. **Getting started**, then **Import as dataset** on *Telecom customer churn*. You can also download `training.csv` and upload it through **Datasets → Create dataset**, as a customer would.
2. **Compare algorithms**: the estimated cost appears before you run. Run it, then press **Choose** on the recommended algorithm. That approves its version and rejects the others.
3. **Deploy to endpoint → Create endpoint**. Try **Test inference**.
4. On **Monitoring**, upload `batch_01_sep.csv` … `batch_06_feb_unlabeled.csv` in order (download them from Getting started). Expected outcome:

| Batch | What changed in the data | Drift | F1 decay | Policy gate | Result |
|---|---|---|---|---|---|
| Sep, Oct | nothing | stable | ~0 | SKIP (healthy) | keep v1 |
| Nov | price rise, contract mix shifts | drift | small | SKIP (*virtual drift*: inputs moved, accuracy didn't, so no spend) | keep v1 |
| Dec | competitor poaches a new segment | drift | ≈ 0.19 | WAIT (first degraded batch; persistence rule) | keep v1 |
| Jan | same | drift | ≈ 0.19 | **APPROVE_RETRAINING** | retrain → quality gate → **promoted** (F1 ≈ 0.44 → 0.59 on the newest data) |
| Feb (no labels) | outcomes not known yet | moderate | n/a | WAIT (unlabelled drift; cooldown) | keep new version |

The FreshRetail sample is offered too, with the project's original features, split by date into training days and four later batches.

## API (`/api/v2`)

| Method & path | Purpose |
|---|---|
| `GET /summary`, `GET /options` | Console overview; algorithms, instance types, policy defaults |
| `GET /samples`, `GET /samples/{key}/{file}`, `POST /samples/{key}/import` | Sample data |
| `POST /datasets/inspect` (multipart) → `POST /datasets` | Stage + infer schema, then create with chosen columns |
| `GET /datasets`, `GET/DELETE /datasets/{id}` | |
| `POST /training-jobs`, `GET /training-jobs`, `GET /training-jobs/{id}` | Asynchronous training jobs with logs |
| `GET /model-groups`, `GET /model-packages[?group=]`, `GET /model-packages/{id}` | Registry |
| `POST /model-packages/{id}/approval` | `Approved` / `Rejected` / `PendingManualApproval` |
| `POST /endpoints`, `GET /endpoints`, `GET/DELETE /endpoints/{id}` | Endpoints |
| `POST /endpoints/{id}/invocations` | `{"instances": [{feature: value, …}]}` → labels + scores |
| `POST /endpoints/{id}/batches` (multipart CSV) | Score + monitor + policy decision (+ auto-retrain) |
| `GET /endpoints/{id}/monitoring`, `GET /endpoints/{id}/batches/{n}/predictions` | History; predictions CSV |
| `POST /endpoints/{id}/deploy`, `/rollback`, `PATCH /endpoints/{id}/monitoring` | Operations |
| `GET /endpoints/{id}/retrain-preview[?algorithm=]`, `POST /endpoints/{id}/retrain` `{"algorithm": null}` | Retrain plan (data, hold-out, estimated cost), then start |
| `GET /datasets/{id}/estimate`, `POST /comparisons`, `GET /comparisons[/{id}]`, `POST /comparisons/{id}/choose` | Compare algorithms: cost first, run, choose |
| `POST /datasets/target-preview` `{upload_id, rule}` | Preview a yes/no target built from a number column |

## Scope and honest limits

What it supports: **yes/no prediction (binary classification) on one table (CSV) at a time**. A target that is a number can be turned into a yes/no question with a cut-off.

What it does not do:

| Area | Not supported |
|---|---|
| Problem types | Regression (predicting a number as a number), multi-class (3+ outcomes), clustering, time-series forecasting |
| Data | Images, audio, long free text; joining several files; reading from a database or cloud storage; files over 16 MB; more than 500,000 labelled training rows; categorical columns with more than 50 distinct values (treated as IDs) |
| Features | Automatic feature engineering (e.g. day-of-week from a date); the timestamp is used for ordering and splitting only |
| Training | Algorithms beyond Random Forest, Gradient Boosting and Logistic Regression; automatic hyperparameter search; GPUs; cancelling a running job |
| Monitoring | Live streaming (batches are uploaded); measuring accuracy on batches without outcomes (drift is still measured) |
| Platform | Multiple machines or workers; user accounts, roles and permissions |


- Binary classification matches what the policy gate (F1 decay) and the quality gate (ΔF1, recall floor) are designed and validated for. Regression would need its own decay metric and gate thresholds; this is future work.
- It is a **single-process** platform: jobs run on a thread pool inside the API, and metadata is stored as atomic JSON files. Instance types decide the job's CPU parallelism (capped at the machine's cores) and the **proxy cost** (runtime × published on-demand hourly rate). They are not separate machines.
- Model artifacts are joblib files and are hashed for integrity. Only load artifacts that Studio itself produced.
- Tests: `pytest tests/test_studio_api.py` covers schema inference, all three algorithms, approval rules, invocation, and the full drift → retrain → quality gate → promote → rollback loop.
