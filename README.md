# Sales forecasting demo pipeline (Rossmann stores)

Daily store-sales forecasting as a small three-part system:

```
┌──────────────────────┐   REST/JSON    ┌────────────────────────────────────────┐
│  Streamlit frontend  │ ─────────────► │  FastAPI ML microservice (own process) │
│  streamlit_app/      │                │  api/                                   │
│  EDA · Train ·       │                │  training · persistence · inference     │
│  Compare · Forecast  │                │  Random Forest · LightGBM · Keras MLP   │
└──────────────────────┘                └───────────────┬────────────────────────┘
┌──────────────────────┐   REST/JSON                    │ saves / loads
│  Notebook client     │ ─────────────►                 ▼
│  notebooks/          │                         models/<name>/   (artifacts)
└──────────────────────┘
        both read only the CSV files (Streamlit, for EDA charts)  ◄──  data/
```

* The **frontend and the notebook never import ML code** (enforced by `tests/test_architecture.py`).
* The **service** owns training, persistence and inference. Each training runs in a short-lived child process, so
  `/health` keeps answering while a model trains and TensorFlow's memory is released afterwards.
* Target: `logSales = log(1 + Sales)`; forecasts are reported on the `Sales` scale (`expm1`).

## About the data (please read)

The prompt for this project refers to prepared files `rossm_train_df.csv` / `rossm_test_df.csv` and to two course notebooks
(`nb08`, `nb09`). Only the three **raw Kaggle files** (`train.csv`, `test.csv`, `store.csv`) were available when this was built, so:

* `scripts/prepare_data.py` rebuilds the two prepared files from raw `train.csv` + `store.csv`: **100 stores** (random sample, seed 42,
  among stores with a complete daily history and a known competition distance), one row per store per day,
  `rossm_train_df.csv` = 2013-01-01 … 2014-12-31 (73,000 rows), `rossm_test_df.csv` = 2015-01-01 … 2015-07-31 (21,200 rows).
  The prepared files are **included** in `data/`, so you do not need to run the script unless you want to rebuild them.
* Kaggle's `test.csv` has no `Sales` column (it covers Aug–Sep 2015), so it cannot be used for evaluation and is not used.
* The notebooks were not available, so the EDA and modelling follow the written specification, not the notebooks' code.
  The exact 100 stores of your course files may therefore differ, and so may the numbers.
* If you have your own `rossm_*_df.csv` files, point `DATA_DIR` at them. They need the columns `Store, Date, Sales, Customers, Open,
  Promo, StateHoliday, SchoolHoliday, StoreType, Assortment, CompetitionDistance` (other columns are ignored/recomputed).

## Installation

Python 3.11+ (built and verified with 3.12). From the project root (`app_sales_forecasting/`):

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # TensorFlow is large (~0.6 GB); it is needed for the Keras MLP
# (requirements-lock.txt is the exact `pip freeze` of the environment this was verified in, if you need to reproduce it 1:1)
```

## Configuration

Environment variables (all optional; copy `.env.example` to `.env` to set them in a file — real environment variables win):

| Variable | Default | Used by |
|---|---|---|
| `DATA_DIR` | `./data` | API, Streamlit (EDA) |
| `MODELS_DIR` | `./models` | API |
| `API_URL` | `http://127.0.0.1:8000` | Streamlit, notebook |
| `TRAIN_IN_SUBPROCESS` | `1` | API (set `0` to train inside the server process) |

Paths are resolved relative to the project files, not the working directory.

## Running (all commands from the project root `app_sales_forecasting/`, venv activated)

| What | Command |
|---|---|
| 1. ML service (start this first) | `uvicorn api.main:app --port 8000` |
| 2. Streamlit app (second terminal) | `streamlit run streamlit_app/app.py` |
| Notebook (service must be running) | `jupyter lab notebooks/client_demo.ipynb` (`pip install jupyterlab` first) or open it in VS Code |
| Tests (no service needed) | `python -m pytest` |
| Rebuild the CSVs (optional) | `python scripts/prepare_data.py --raw-dir /path/to/folder/with/train.csv` |

Interactive API docs: <http://127.0.0.1:8000/docs>.

### Using the app
1. **EDA** – sidebar filters (date range, stores, open days only) apply to every chart.
2. **Train** – choose model, features and hyperparameters, press **Train Model** (≈ 5–60 s per model on a laptop). Nothing trains until you press it.
3. **Compare** – metrics table + bar chart for all trained models and the baseline; overlaid actual-vs-predicted series for one store.
4. **Forecast** – *Holdout* (2015, real calendar, with metrics and CSV download) and *Scenario* (future dates; set Promo / SchoolHoliday /
   StateHoliday / Open for the range, then edit single days in the table; shows the effect of Promo on vs off).

Three models (`random_forest`, `lightgbm`, `mlp` – default settings) are shipped pre-trained in `models/` so Compare and Forecast work immediately.
Delete a model folder (or use `DELETE /models/{name}`) and retrain whenever you like.

## Modelling details

* **Open days only.** ≈ 17 % of rows are closed days (`Sales == 0`). Models train and are scored on open days; closed days are forecast as 0.
* **No leakage.** `Customers` is never a feature. `logMonthSales` = log(1 + store's mean *monthly total* sales) is computed from the
  **training period only** and stored with every model (`store_stats.json`), then reused at inference.
* **Features** – numerical: `Promo, SchoolHoliday, logMonthSales, CompetitionDistance`; categorical: `Store, StateHoliday, StoreType, Assortment,
  weekday, monthday, month` (calendar features derive from `Date`; `weekday` 0 = Monday). The user can train on any subset.
* **Preprocessing** – scikit-learn `ColumnTransformer` (median / most-frequent imputers, `OneHotEncoder(handle_unknown="ignore")`),
  fitted on training data only and saved with each model. The MLP additionally standardises inputs and the target (`StandardScaler`, inverse-transformed on prediction).
* **Models** – `RandomForestRegressor` (`max_features=0.5` fixed to keep it fast), `LGBMRegressor` with early stopping (50 rounds) on the validation set,
  Keras `Sequential` MLP (Dense+ReLU+Dropout, linear output, MAE loss, Adam). All share one interface (`fit / predict / save / load`) in `api/models.py`. Fixed seed 42.
* **Evaluation** – train on the train file; the 2015 file is split by date: **validation** = before 2015-04-01 (early stopping, learning curves),
  **test** = from 2015-04-01 (final metrics only). Metrics on open days: RMSE on `logSales`, and MAE, RMSE, WAPE, R² on `Sales`.
  **Baseline** = the store's mean training-period sales for that weekday.
* **Feature importance** – Random Forest (impurity) and LightGBM (gain); one-hot columns are summed back to the original feature.

### Reference results (full data, this repo's default settings, single CPU core)

| Model | Train time | Test RMSE(logSales) | Test MAE | Test WAPE | Test R² |
|---|---|---|---|---|---|
| Baseline (store × weekday mean) | – | 0.2222 | 1,293 | 17.7 % | 0.656 |
| Random Forest | ≈ 18 s | 0.1556 | 807 | 11.0 % | 0.847 |
| LightGBM | ≈ 2 s | 0.1533 | 808 | 11.1 % | 0.853 |
| Keras MLP | ≈ 35–70 s | 0.1439 | 779 | 10.7 % | 0.861 |

## REST API

Errors return `{"detail": "<readable message>"}`: **404** unknown model · **409** no trained model yet (or a training run is already in progress) ·
**422** invalid input (unknown store, bad parameter, unknown feature, dates without calendar data and no scenario, …).

| Method & path | Purpose |
|---|---|
| `GET /health` | status, list of trained models, `training` info while a run is active |
| `GET /data/info` | stores, periods, features, tunable parameters (with defaults/limits) per model |
| `POST /train` | train and save a model; returns metadata, metrics, learning curve, feature importance |
| `GET /models`, `GET /models/{name}`, `DELETE /models/{name}` | list / inspect / delete |
| `GET /models/{name}/evaluation` | open-day actual vs predicted for validation and test (used for the scatter/residual plots) |
| `POST /predict`, `POST /predict/batch` | one store-day / many store-days |
| `POST /forecast` | holdout (no `scenario`) or scenario forecast for stores × date range |

```bash
curl localhost:8000/health

# train LightGBM on a feature subset with custom parameters (defaults are used for omitted ones)
curl -X POST localhost:8000/train -H 'Content-Type: application/json' -d '{
  "model_type": "lightgbm", "name": "lgb_small",
  "features": ["Promo", "SchoolHoliday", "logMonthSales", "weekday", "month", "Store"],
  "params": {"num_leaves": 50, "learning_rate": 0.05}}'

# MLP: hidden_layers is a list of ints
curl -X POST localhost:8000/train -H 'Content-Type: application/json' -d '{
  "model_type": "mlp", "name": "mlp_small", "params": {"hidden_layers": [128, 64], "epochs": 10}}'

curl localhost:8000/models/lgb_small

# one store-day (store 45 is one of the 100 stores; see /data/info)
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "model": "lightgbm", "store": 45, "date": "2015-06-02", "promo": 1, "school_holiday": 0, "state_holiday": "0", "open": 1}'

curl -X POST localhost:8000/predict/batch -H 'Content-Type: application/json' -d '{
  "model": "lightgbm", "items": [{"store": 45, "date": "2015-06-02", "promo": 1}, {"store": 66, "date": "2015-06-07", "open": 0}]}'

# holdout forecast: real 2015 calendar, returns actuals + metrics per store and for the daily total
curl -X POST localhost:8000/forecast -H 'Content-Type: application/json' -d '{
  "model": "lightgbm", "stores": [45, 66], "start_date": "2015-04-01", "end_date": "2015-07-31"}'

# scenario forecast: future dates, Promo on, Sunday closed by default, one per-day override
curl -X POST localhost:8000/forecast -H 'Content-Type: application/json' -d '{
  "model": "lightgbm", "stores": [45], "start_date": "2015-08-03", "end_date": "2015-08-16",
  "scenario": {"promo": 1, "school_holiday": 0, "state_holiday": "0",
               "overrides": [{"date": "2015-08-05", "open": 0}]}}'

curl -X DELETE localhost:8000/models/lgb_small
```

Scenario semantics: a field left `null` takes the actual value if the date exists in the data, else a default
(`promo 0`, `school_holiday 0`, `state_holiday "0"`, `open` = Monday–Saturday open / Sunday closed). Per-day `overrides` win over the range values.
Metrics are only returned for holdout forecasts (a changed calendar would make them misleading).

## Where artifacts are stored

`models/<name>/` (one folder per model; written atomically via a temp folder):

| File | Content |
|---|---|
| `meta.json` | name, type, features, parameters, seed, metrics (model + baseline), learning curve, importance, timings |
| `preprocessor.joblib` | fitted scikit-learn pipeline (imputers, one-hot encoder, scaler for the MLP) |
| `model.joblib` (RF, LightGBM) / `model.keras` + `target_scaler.joblib` (MLP) | the fitted model |
| `forecaster.json` | features / params / learning curve needed to rebuild the forecaster |
| `store_stats.json` | `logMonthSales` per store, computed from the training period only |
| `evaluation.csv.gz` | open-day validation/test predictions for the diagnostic plots |

All saved models are loaded when the service starts. Re-using a model name overwrites it.

## Project layout

```
api/              config.py data.py features.py metrics.py models.py schemas.py service.py main.py
streamlit_app/    app.py (home) · pages/1_EDA … 4_Forecast.py · api_client.py (REST only) · eda_data.py · ui.py · settings.py
notebooks/        client_demo.ipynb  (REST-only client, executed)
models/           saved artifacts
data/             rossm_train_df.csv, rossm_test_df.csv
scripts/          prepare_data.py
requirements.txt  pinned direct dependencies · requirements-lock.txt  full pip freeze of the verified environment
tests/            features/leakage · model round trips · API endpoints & errors · architecture
```

## Limitations

* Training is a synchronous request (a long client timeout is used); only one training runs at a time (a second one gets HTTP 409).
* Hyperparameter ranges are sanity limits, not tuned recommendations; Random Forest's `max_depth` defaults to 20 to keep it fast.
* The service is a teaching demo: no authentication, database or Docker.
* Stores the models have never seen cannot be forecast (HTTP 422) – `Store` and `logMonthSales` are store-specific.
