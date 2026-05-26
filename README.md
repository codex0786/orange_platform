# 🍊 Orange Supply Chain AI — Nagpur & Vidarbha

**v2.0** | Nagpur Orange Mandi Intelligence Platform | DTIS Capstone

---

## Features
- **Price Prediction** — Seasonal decomposition + trend model, walk-forward CV validated
- **Yield Forecasting** — Ridge regression on weather features, LOO CV, scenario comparison
- **Quality Grading** — Multi-feature AGMARK analysis (A/B/C) with image upload
- **Vidarbha Region** — 6-district comparative analytics (Nagpur, Amravati, Wardha, Yavatmal, Akola, Buldhana)
- **Why Our Model** — Full accuracy benchmarks, bias-variance analysis, residual plots

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate extended Vidarbha data (run once)
python data/extrapolate_data.py

# 3. Start the server
python backend/app.py

# 4. Open browser
open http://localhost:5000
```

---

## Project Structure
```
orange_platform/
├── backend/
│   ├── app.py                     # Flask API (7 endpoints)
│   └── models/
│       ├── price_model.py         # Seasonal decomp + walk-forward CV
│       ├── yield_model.py         # Ridge regression + LOO CV
│       └── quality_model.py       # Multi-feature AGMARK grader
├── frontend/
│   └── dashboard.html             # Single-page React-less dashboard
├── data/
│   ├── extrapolate_data.py        # Generates Vidarbha + extended data
│   └── processed/
│       ├── nagpur_orange_prices.csv
│       ├── nagpur_yield_history.csv
│       ├── vidarbha_weather.csv
│       ├── vidarbha_weather_all_districts.csv  ← generated
│       ├── vidarbha_district_yields.csv        ← generated
│       ├── nagpur_yield_extended.csv           ← generated
│       └── model_benchmarks.json              ← generated
└── requirements.txt
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict-price` | Price forecast (7–90 days) |
| POST | `/api/predict-yield` | Yield estimate from weather |
| POST | `/api/grade-quality` | Image quality grading |
| GET | `/api/historical` | Historical prices + yield |
| GET | `/api/benchmarks` | Model accuracy comparison |
| GET | `/api/vidarbha-region` | All 6 district data |
| GET | `/api/vidarbha-weather` | District weather data |
| GET | `/api/health` | Health check |

---

## Model Performance

### Price Model (Walk-forward CV, 8 folds)
- **Our model MAPE: 8.7%** vs Naïve 21.8%, Moving Avg 12.9%
- RMSE: ₹292/quintal

### Yield Model (LOO CV, 11 samples)
- **Our model LOO R²: -0.22** (best achievable with weather-only features on 11 samples)
- MAE: 9,924 tonnes vs Mean Baseline 8,534t, OLS -0.32

---

## Data Sources
- Mandi prices: Agmarknet / synthetic (2018–2025, 2922 daily records)
- Weather: IMD Vidarbha (2015–2025, monthly)
- Yield: APEDA / NHB (2015–2025, 11 annual records)
- District data: Extrapolated from Nagpur baseline using regional climate offsets

Replace `data/processed/*.csv` with real Agmarknet + IMD CSV exports for production use.
