# Inventory Intelligence · Inventory Demand Forecasting & Stock Management

A standalone logistics software portfolio demonstration using **entirely fictional data**. It combines a normalized SQLite database, a one-week-ahead forecasting model, inventory planning rules, a local Flask dashboard and read-only REST API. This is new educational portfolio work inspired by general commercial logistics software experience, not an extract from any employer system, and not real-world production evidence.

## Architecture

```text
Deterministic synthetic sales + stock + promotion plans
    → SQLite relational schema
    → past-only lag and rolling-average features
    → chronological train / validation / holdout comparison
    → saved scikit-learn forecasting pipeline
    → illustrative stock replenishment rules
    → Flask dashboard and JSON REST endpoints
```

The database has four tables: product, sales, inventory, and plan. Primary/foreign keys, constraints and a week index preserve record integrity. Sales history includes 156 weekly observations across each of 12 fictional products (1,872 rows). The first four weeks provide lags. Promotions are assumed to be planned in advance, not inferred from future demand.

## Forecast evaluation

| Split | Product-weeks | Chronological weeks |
|---|---:|---|
| Training | 1,440 | 4–123 |
| Validation | 192 | 124–139 |
| Holdout test | 192 | 140–155 |

Ridge regression, random forest and gradient boosting are compared on validation MAE. The best validation model is evaluated once on the final 16 weeks against a previous-week naïve forecast. Each prediction uses only actual sales from preceding weeks; no training on test outcomes. The final deployed demo uses the same training-only model, not a model refitted on holdout.

Results from a seeded **synthetic** benchmark:

| Holdout model | MAE (units) | RMSE (units) | WAPE |
|---|---:|---:|---:|
| Previous-week baseline | 13.99 | 21.08 | 13.51% |
| Random forest | 7.77 | 10.69 | 7.50% |

The 44.5% reduction in MAE demonstrates the simulated pipeline, not commercial forecasting performance. Detailed metrics, including per-SKU error and validation scores, are in [artifacts/metrics.json](artifacts/metrics.json).

## Running on Windows (Python 3.12)

Open Command Prompt inside the project directory:

```bat
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_demo.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8002. Stop the local server with Ctrl+C. The demo does not connect to external services. The build script regenerates local demo artifacts only. Public source omits the generated SQLite database and model; both are regenerated in seconds.

To verify the saved-model holdout independently:

```bat
.\.venv\Scripts\python.exe evaluate_model.py
```

## Read-only API

| Method and path | Result |
|---|---|
| GET /api/health | Service status |
| GET /api/products | SKU and product list |
| GET /api/inventory | Full inventory plan |
| GET /api/forecast/PKG-001 | Forecast and stock recommendation for one SKU |
| GET /api/history/PKG-001?weeks=12 | Ordered historical weekly sales |
| GET /api/metrics | Model selection and test metrics |

Unknown SKUs return 404, invalid history limits return 400, and POST is not supported. SQLite opens in read-only mode in the app; SQL parameters are bound rather than interpolated.

## Illustrative inventory rules

Plan for one week: round forecast demand up to units, add safety stock, subtract on-hand and incoming stock, and round a positive shortage up to pack size. Cost is the suggested units times fictional unit cost. The system does not transmit orders or interact with suppliers.

## Tests and limitations

22 automated tests cover deterministic records, database constraints, temporal separation, past-only features, stock rules, saved-model reproduction, dashboard and REST responses. All data are generated, not independently representative of logistics businesses. Actual deployment would need data quality checks, forecast drift evaluation, variable lead times, service-level and cost optimization, security, authentication, and human oversight. The local demo is not a production inventory or financial decision system. Load only the locally generated joblib model; never load untrusted pickle/joblib files.

Developed as an AI-assisted, reproducible portfolio demonstration; no proprietary code or customer information is used.
