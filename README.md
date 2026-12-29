# RealyticsAI

A chat assistant for Bengaluru residential property that routes natural-language questions to an XGBoost price model, a filter-based property search, and a Gemini-backed advice layer.

This is a learning project. It runs locally, is not deployed, and its price estimates are not valuations.

## What it does

- **Intent routing.** Each message is classified by Gemini into price prediction, property search, market analysis or general query. If the LLM reply cannot be parsed as JSON, a keyword and regex classifier takes over.
- **Price prediction.** A multi-turn conversation collects BHK, area, bathrooms, balconies and location (Gemini extracts the fields, a state object keeps them between turns), then an XGBoost regressor returns an estimate in lakhs.
- **Property search.** Pandas filters on location, maximum price, BHK and minimum area return the five cheapest matching rows. Gemini writes the summary text.
- **Market analysis.** Gemini answers with dataset summary statistics (row count, mean price, price range, most frequent locations) added to the prompt.
- **Negotiation advisor.** A FastAPI service compares a buyer's target price with the asking price, stores sessions and turns in SQLite, rate-limits to 10 requests per minute per user, and falls back to rule-based text when Gemini is unavailable.
- **Interfaces.** A terminal chat (Rich) and a single-page web UI served by Flask.

## Architecture

```mermaid
flowchart TD
    UI["Web UI<br/>frontend/index.html, App.js"] -->|"POST /api/chat"| Flask["Flask server<br/>web_server.py, port 5000"]
    CLI["Terminal chat<br/>realytics_ai.py"] --> Bot
    Flask --> Bot["FixedUnifiedChatbot<br/>realytics_ai.py"]
    Bot -->|"classify intent"| Gemini["Google Gemini API"]
    Bot -->|"price"| Price["RealyticsAIChatbot<br/>src/chatbot.py"]
    Bot -->|"search"| Search["ImprovedPropertyRecommender<br/>pandas filters"]
    Bot -->|"market, general"| Gemini
    Price --> State["ConversationState<br/>src/conversation"]
    Price --> Model["XGBoost model and scaler<br/>data/models/*.pkl, not tracked"]
    Price --> CSV[("data/bengaluru_house_prices.csv")]
    Search --> CSV
    Flask -->|"proxy /api/negotiate"| API["FastAPI<br/>backend/main.py, port 8000"]
    API --> Neg["Negotiation routes<br/>backend/negotiation"]
    Neg --> DB[("SQLite<br/>realyticsai.db")]
    Neg --> Gemini
    CSV --> Train["src/train_model_memory_efficient.py"]
    Train --> Model
```

Request path for a chat message: `frontend/App.js` → `web_server.py` → `FixedUnifiedChatbot.process_query` → one of four handlers. Only the negotiation feature uses the FastAPI process.

## Tech stack

| Area | Used |
|------|------|
| Model | XGBoost, scikit-learn (`RobustScaler`, `RandomizedSearchCV`, `KMeans`), pandas, NumPy |
| LLM | Google Gemini through `google-generativeai` (`gemini-2.0-flash`, `gemini-2.0-flash-lite`) |
| Web | Flask + flask-cors (chat API and static files), FastAPI + Uvicorn (negotiation API) |
| Storage | SQLite through SQLAlchemy async sessions (`aiosqlite`) |
| Frontend | Plain HTML, CSS and JavaScript; Chart.js, marked and DOMPurify from CDNs |
| Tooling | Rich (terminal UI), pytest, MLflow (one training script) |

## Results

Three evaluation runs are recorded in `data/models/`. Prices are in lakhs of rupees.

| Run | Test R² | Test RMSE | Test MAE | Features | Train / test rows | File |
|-----|---------|-----------|----------|----------|-------------------|------|
| 2025-10-23 | 0.773 | 12.36 | 9.45 | 25 | 114,976 / 28,745 | `fixed_model_metrics.json` |
| 2025-10-30 | 0.998 | 4.50 | 3.79 | 13 | 115,269 / 28,818 | `model_metrics.json` |
| 2026-12-29 (rerun) | 0.960 | 17.20 | 8.32 | 25 | 116,149 / 29,038 | `rerun_20261229_metrics.json` |

How to read them:

- **The 2025-10-23 and 2026-12-29 rows come from the same two scripts,** `src/train_model_memory_efficient.py` and `src/evaluate_fixed_model.py`. No feature is derived from price, and train and test scores match in both runs (R² 0.772 / 0.773 and 0.959 / 0.960). Hyperparameters are chosen by randomised search on a sample (`data/models/best_params_*.txt`), then fitted on the full set with early stopping.
- **The rerun did not reproduce 0.773.** Run from a fresh clone on 2026-12-29 (Python 3.12, pandas 3.1, scikit-learn 1.10, XGBoost 3.5), the same scripts scored 0.960. The cleaned row counts differ between the two result files, and so does the price spread their RMSE and R² imply, which suggests the 2025 run used an earlier version of the data file. That cause is not confirmed. For the rerun model, the training script's own held-out split reported R² 0.996, so the two scripts do not prepare features identically.
- **The 0.998 run should not be quoted as accuracy.** Its training script is not in the repository. The evaluation script (`get_xgboost_metrics.py`) rebuilds a feature set that includes a smoothed mean price per location, computed on the whole dataset before the train/test split. That is a target-derived feature.
- **An earlier model was discarded for leakage.** It reached a train R² of 0.9998 because a `price_per_sqft` feature exposed the target. The feature was removed (`src/models/feature_engineering_advanced.py`; notes in `docs/archive/OVERFITTING_FIXES_APPLIED.md`).
- **The dataset looks generated.** The tracked CSV has 150,000 rows with sequential IDs and 242 locations of near-equal size, and price per square foot takes only about 60 distinct values. Its source is not documented. The scores describe fit to this file, not accuracy on the real Bengaluru market.

## Getting started

Requirements: Python 3 and a Gemini API key. The project was developed on Linux.

```bash
git clone https://github.com/maazahmed17/RealyticsAI.git
cd RealyticsAI
pip install -r requirements.txt
pip install -r backend/requirements.txt   # FastAPI negotiation service

cp .env.example .env                      # then set your own key
```

Variables read from `.env`:

| Variable | Purpose |
|----------|---------|
| `GEMINI_API_KEY` | Required. Used by the chat router, the price chatbot and the negotiation handler. |
| `MODEL_NAME` | Gemini model for the negotiation handler. Defaults to `gemini-2.0-flash`. |

One step is needed before the first run: **train a model.** Model files (`*.pkl`) are git-ignored, so none ship with the repository. Data and model paths are resolved from the repository root, so the commands work from any directory.

The two commands below were re-run from a fresh clone on 2026-12-29 (Linux, Python 3.12). The chat, web and API entry points were not re-run; they need a Gemini key.

```bash
python src/train_model_memory_efficient.py   # writes xgboost_fixed_*.pkl, scaler and feature list to data/models/
python src/evaluate_fixed_model.py           # writes data/models/fixed_model_metrics.json
```

Run it:

```bash
python realytics_ai.py            # terminal chat
python web_server.py              # web UI and chat API on http://localhost:5000
python run_unified_system.py      # menu: 1 = terminal chat, 2 = FastAPI (8000) + Flask (5000)
uvicorn backend.main:app --port 8000   # negotiation API only; docs at /api/docs
```

Tests:

```bash
pytest tests/negotiation/test_policy.py   # rule-based negotiation policy, no server needed
```

The other negotiation tests need `pytest-asyncio`. `tests/negotiation/test_negotiation_simple.py` and the scripts in `tests/unit/` need a running server or a locally trained model.

## Project structure

```
RealyticsAI/
├── realytics_ai.py            # intent router, property search, terminal chat
├── web_server.py              # Flask app: chat API, static frontend, negotiation proxy
├── run_unified_system.py      # launcher menu
├── get_xgboost_metrics.py     # evaluation script behind model_metrics.json
├── config/settings.py         # paths and GEMINI_API_KEY
├── src/
│   ├── chatbot.py             # price-prediction conversation and inference
│   ├── conversation/          # per-session property state
│   ├── models/                # feature engineering, XGBoost strategy, metrics helpers
│   ├── train_model_memory_efficient.py
│   └── evaluate_fixed_model.py
├── backend/
│   ├── main.py                # FastAPI app
│   ├── negotiation/           # routes, ORM models, policy, Gemini handler
│   ├── api/routes/            # predict, chat (stub), health, recommend
│   └── services/              # earlier and experimental service code
├── frontend/                  # index.html, App.js, styles.css
├── data/                      # CSV dataset, recorded metrics and feature lists
├── tests/                     # negotiation tests, prediction scripts
└── docs/archive/              # development notes
```

## Status and limitations

- **No trained model is included.** Model files are git-ignored, so the training step comes first. MLflow runs go to a local `mlruns/` folder unless `MLFLOW_TRACKING_URI` is set.
- **Recorded results disagree.** The 2025 and 2026 runs of the same scripts score 0.773 and 0.960, and the cause is not confirmed (see Results).
- **Dataset provenance is unknown** and the data appears to be generated (see Results). The scores describe fit to this file, not the real market.
- **Training and inference build features separately.** `src/chatbot.py` recreates the engineered features by hand and fills anything the model expects but it does not build with 0. Property age, floor and parking are fixed defaults at inference. This parity is not tested.
- **The displayed price range is a flat ±10%**, not an interval derived from model error.
- **Property search is filtering, not a learned recommender.** Results are sorted by price. A TF-IDF recommender exists under `backend/services/recommendation_service/` but is not connected to the chat path.
- **Market analysis is LLM text** over four dataset summary statistics. No trend model exists.
- **Negotiation is buyer-side only**, with counter-offers from fixed thresholds around a valuation.
- **Unwired code.** `src/guardrails.py` and `src/presentation/formatter.py` are instantiated but never applied to a prediction. `/api/v1/chat` on FastAPI is a keyword stub; the real chat logic is in the Flask path. `frontend/src/components/` is an unfinished React variant.
- **Dependencies are not consolidated.** Two requirements files overlap with different pins, and `pytest-asyncio` is missing from both.
- **No authentication, no CI, development servers only.**

## Origin and acknowledgements

- The pipeline scaffolding in `backend/services/price_prediction/` (`ingest_data.py`, `handle_missing_values.py`, `feature_engineering.py`, `outlier_detection.py`, `data_splitter.py`, `model_building.py`, `model_evaluator.py` and `steps/`) is adapted from Ayush Singh's public `prices-predictor-system` ZenML/MLflow tutorial project. It is kept for reference and is not on the application's request path.
- `backend/services/recommendation_service/data/dataproperties.csv` (13,320 rows) has the schema and size of the public "Bengaluru House Data" set from Kaggle.
- Language model responses come from Google Gemini.

## Author

Maaz Ahmed · [github.com/maazahmed17](https://github.com/maazahmed17)
