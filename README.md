# Titanic Survival Risk — Module 2 Project

A two-service ML system, not two disconnected assignments. **Part A** (EDA and
dashboard) and **Part B** (containerised model API) are one repository, one Docker
image, and one `docker compose up`.

The Streamlit dashboard does **not** load `model.pkl`. It POSTs to the FastAPI
container over HTTP, exactly as a real front end would.

```
Colab EDA  ──▶  eda_findings.json  ──┐
                                     ├──▶  Streamlit dashboard :8501
src/train.py ──▶ model.pkl ──▶ FastAPI :8000  ◀── HTTP ──┘
```

## Problem framing

Given manifest data, score each passenger's survival probability so rescue capacity
can be prioritised. The costs are asymmetric: a missed survivor (false negative)
costs a life, a wasted lifeboat slot (false positive) costs a seat. **Recall matters
more than accuracy**, and the decision threshold is tuned against a 3:1 FN:FP cost
ratio rather than left at 0.5.

The target is 62/38 — imbalanced enough to require stratified splitting, not so
imbalanced that SMOTE is warranted. `class_weight="balanced"` is the right tool at
this ratio, and the repo says so rather than applying SMOTE for show.

## Quick start

```bash
docker compose up --build    # trains inside the image, then API :8000 + dashboard :8501
```

That is the only command needed — the build retrains the model so `model.pkl` is
always written by the same scikit-learn version that unpickles it.

To work locally instead:

```bash
pip install -r requirements-dev.txt
python src/train.py          # trains, runs the leakage experiment, writes model.pkl
pytest -q                    # 8 contract tests
mlflow ui                    # experiment tracking at :5000
```

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501
- MLflow UI: `mlflow ui` → http://localhost:5000

## The leakage experiment

The headline result. Same model, same split, same hyperparameters. The only
difference is **when** the encoder and scaler were fitted relative to the split.

| Run | Test AUC |
|---|---|
| Leaky — `Ticket` target-encoded on the full frame, scaler and imputer fitted pre-split | **0.978** |
| Correct — split first, everything fitted on train only | **0.822** |
| Inflation | **+0.156** |

The leaky number is what a careless notebook reports and what production then fails
to reproduce. Reproduce it yourself: `python src/train.py` prints both. Code in
`src/train.py::leakage_experiment`.

## Model

Random forest, selected over logistic regression by 5-fold stratified CV on F1.
`GridSearchCV` over depth, estimators and leaf size. Metrics on the held-out test
set (touched once):

| Metric | Value |
|---|---|
| AUC | 0.843 |
| F1 | 0.768 |
| Precision | 0.707 |
| Recall | 0.841 |
| Threshold | 0.46 (cost-weighted, not 0.5) |

Recall is deliberately higher than precision — that is the FN:FP asymmetry showing
up in the numbers.

## Feature engineering

| Feature | Why |
|---|---|
| `title` from `Name` | `Master` isolates boys, who survive at near-female rates. Also drives group-wise age imputation. |
| `cabin_known` + `deck` | `Cabin` is 77% missing and **MNAR** — the absence tracks class. Kept as an indicator instead of dropped. |
| `family_size` + `family_bucket` | Non-linear: survival peaks at 2–4, collapses for solo and large families. |
| `ticket_group` | Shared ticket number = travelling together. Counted with a hash map in one pass. |

### The DSA bit

`src/features.py::fit_ticket_counts` builds ticket group sizes with a dict in a
single pass — **O(n) time, O(n) space**. The naive pairwise comparison is O(n²);
on 891 rows that is ~800k comparisons instead of 891. It is also fitted on train
only, because counting across the whole frame is a leak (see above).

## Repository map

```
├── notebooks/01_eda_colab.ipynb   Part A — EDA, exports eda_findings.json
├── src/features.py                feature engineering + hash-map ticket grouping
├── src/train.py                   Pipeline, CV, tuning, threshold, leakage experiment, MLflow
├── api/app.py                     FastAPI: /predict, /predict-batch, /health, /model-info
├── dashboard/dashboard.py         Streamlit, calls the API over HTTP
├── tests/test_api.py              8 contract tests
├── Dockerfile                     one image, two services
└── docker-compose.yml             command override per service
```

## Module 2 traceability

| Module 2 requirement | Where it lives |
|---|---|
| §2.1 Data cleaning | `notebooks/01_eda_colab.ipynb` cells 3–5 |
| §2.2 Missing values, MCAR/MAR/MNAR | `features.py::build_features` (`cabin_known`); notebook cell 6 |
| §2.2 Fit on train only | `train.py::main` — split precedes every `fit` |
| §2.3 Imbalance handling | `class_weight="balanced"`, `stratify=y`, threshold tuning |
| §2.4 Outliers (IQR) | notebook cell 9 — fares kept with justification |
| §2.5 Scaling | `StandardScaler` inside `ColumnTransformer` |
| §2.6 Encoding | `OneHotEncoder(drop="first")`; target encoding shown as the *leak* |
| §3.1 EDA workflow | `notebooks/01_eda_colab.ipynb` |
| §3.2 Plotly | dashboard, all charts |
| §3.3 Dashboard + storytelling | `dashboard.py`; titles state findings, not chart types |
| §4.2 Bias–variance | `cv_f1_std` in `metadata.json`; depth grid is the complexity knob |
| §4.3 Stratified K-Fold | `train.py` — `StratifiedKFold(n_splits=5)` |
| §4.4 Hyperparameter tuning | `GridSearchCV` over two model families |
| §5.1 Big-O | `features.py::fit_ticket_counts`, documented above |
| §5.2 Hash maps | same |
| §7.1 Git workflow | branches + PRs; see commit history |
| §7.2 Docker | `Dockerfile`, `docker-compose.yml` |
| §7.3 FastAPI vs Streamlit | both present, each doing the job it is suited to |
| §7.5 MLflow | `train.py` logs params, metrics and model per run (`requirements-dev.txt`) |
| §8 Serialise the whole Pipeline | `joblib.dump` of the fitted `Pipeline`, never the bare classifier |

## Two deliberate deviations

**`model.pkl` is committed.** §7.1 says never commit model artifacts. In production
they belong in S3 with the path injected by environment variable. It is committed
here so the repo is inspectable without a training run — but the Docker build
regenerates it anyway, so the container never depends on the committed copy. That
also avoids pickle version skew between whoever trained and whoever serves.

**No cloud deployment.** The image runs anywhere Docker runs; EC2 was scoped out.
`docker compose up` is the reproducible substitute.

## Interview answers this repo can defend

- *What is data leakage?* → the 0.978 vs 0.822 table above, reproducible.
- *Why serialise the whole Pipeline?* → `test_known_signal_direction` in `tests/`
  fails the moment training and serving preprocessing drift apart.
- *Why not accuracy?* → 62/38 with asymmetric costs; F1 and recall, threshold at 0.46.
- *Why does a hash map give O(1)?* → `fit_ticket_counts`, and why it is fitted on
  train only.
