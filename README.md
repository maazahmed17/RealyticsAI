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

Two evaluation runs are recorded in `data/models/`. Prices are in lakhs of rupees.

| Run | Test R² | Test RMSE | Test MAE | Features | Train / test rows | File |
|-----|---------|-----------|----------|----------|-------------------|------|
| 2025-10-23 | 0.773 | 12.36 | 9.45 | 25 | 114,976 / 28,745 | `fixed_model_metrics.json` |
| 2025-10-30 | 0.998 | 4.50 | 3.79 | 13 | 115,269 / 28,818 | `model_metrics.json` |

How to read them:

- **The 0.773 run is the reproducible one.** It comes from `src/train_model_memory_efficient.py` and `src/evaluate_fixed_model.py`. No feature is derived from price. Train R² is 0.772, so there is no train/test gap. Hyperparameters were chosen by randomised search on a 40,000-row sample (`data/models/best_params_20251023_125519.txt`), then fitted on the full set with early stopping.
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
pip install category_encoders             # imported by the feature engineering module

cp .env.example .env                      # then set your own key
```

Variables read from `.env`:

| Variable | Purpose |
|----------|---------|
| `GEMINI_API_KEY` | Required. Used by the chat router, the price chatbot and the negotiation handler. |
| `MODEL_NAME` | Gemini model for the negotiation handler. Defaults to `gemini-2.0-flash`. |

Two steps are needed before the first run:

1. **Fix the paths.** Several modules point at the author's machine (`/home/maaz/RealyticsAI/...`). Replace them in `realytics_ai.py`, `src/guardrails.py`, `src/models/comparables_finder.py`, `src/train_model_memory_efficient.py` and `src/evaluate_fixed_model.py`. For `/api/v1/predict`, also in `backend/services/price_prediction/enhanced_price_predictor.py`.
2. **Train a model.** Model files (`*.pkl`) are git-ignored, so none ship with the repository.

These steps follow the code as written. They have not been re-verified on a clean machine.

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

- **Not portable as cloned.** Absolute paths are hard-coded in 14 Python files, and no trained model is included.
- **Dataset provenance is unknown** and the data appears to be generated (see Results). The scores describe fit to this file, not the real market.
- **Training and inference build features separately.** `src/chatbot.py` recreates the engineered features by hand and fills anything the model expects but it does not build with 0. Property age, floor and parking are fixed defaults at inference. This parity is not tested.
- **The displayed price range is a flat ±10%**, not an interval derived from model error.
- **Property search is filtering, not a learned recommender.** Results are sorted by price. A TF-IDF recommender exists under `backend/services/recommendation_service/` but is not connected to the chat path.
- **Market analysis is LLM text** over four dataset summary statistics. No trend model exists.
- **Negotiation is buyer-side only**, with counter-offers from fixed thresholds around a valuation.
- **Unwired code.** `src/guardrails.py` and `src/presentation/formatter.py` are instantiated but never applied to a prediction. `/api/v1/chat` on FastAPI is a keyword stub; the real chat logic is in the Flask path. `frontend/src/components/` is an unfinished React variant.
- **Dependencies are not consolidated.** Two requirements files overlap with different pins, and `category_encoders` and `pytest-asyncio` are missing from both.
- **No authentication, no CI, development servers only.**

## Origin and acknowledgements

- The pipeline scaffolding in `backend/services/price_prediction/` (`ingest_data.py`, `handle_missing_values.py`, `feature_engineering.py`, `outlier_detection.py`, `data_splitter.py`, `model_building.py`, `model_evaluator.py` and `steps/`) is adapted from Ayush Singh's public `prices-predictor-system` ZenML/MLflow tutorial project. It is kept for reference and is not on the application's request path.
- `backend/services/recommendation_service/data/dataproperties.csv` (13,320 rows) has the schema and size of the public "Bengaluru House Data" set from Kaggle.
- Language model responses come from Google Gemini.

## Author

Maaz Ahmed · [github.com/maazahmed17](https://github.com/maazahmed17)
