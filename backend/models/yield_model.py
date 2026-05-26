"""
yield_model.py - Enhanced Yield Forecasting with full CV and variance analysis
"""
import pandas as pd
import numpy as np
import pickle, os, json, warnings
warnings.filterwarnings("ignore")

YIELD_PATH   = os.path.join(os.path.dirname(__file__), "../../data/processed/nagpur_yield_history.csv")
WEATHER_PATH = os.path.join(os.path.dirname(__file__), "../../data/processed/vidarbha_weather.csv")
DISTRICT_YIELD_PATH = os.path.join(os.path.dirname(__file__), "../../data/processed/vidarbha_district_yields.csv")
EXTENDED_YIELD_PATH = os.path.join(os.path.dirname(__file__), "../../data/processed/nagpur_yield_extended.csv")
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "yield_model.pkl")

FEATURE_COLS = ["monsoon_rainfall_mm", "avg_heat_stress_c", "pre_monsoon_rain", "winter_temp_min"]
TARGET_COL   = "total_yield_tonnes"


def build_features(weather_df, yield_df=None):
    rows = []
    for year in sorted(weather_df["year"].unique()):
        yw = weather_df[weather_df["year"] == year]
        monsoon  = yw[yw["month"].isin([6,7,8,9])]["rainfall_mm"].sum()
        heat     = yw[yw["month"].isin([4,5])]["temp_max_c"].mean()
        pre_mon  = yw[yw["month"].isin([3,4,5])]["rainfall_mm"].sum()
        win_min  = yw[yw["month"].isin([11,12,1,2])]["temp_min_c"].mean()
        row = {"year": int(year), "monsoon_rainfall_mm": monsoon,
               "avg_heat_stress_c": heat, "pre_monsoon_rain": pre_mon,
               "winter_temp_min": win_min}
        if yield_df is not None:
            yrow = yield_df[yield_df["year"] == year]
            if not yrow.empty:
                row[TARGET_COL] = float(yrow.iloc[0][TARGET_COL])
        rows.append(row)
    return pd.DataFrame(rows)


def train_model():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import LeaveOneOut
    from sklearn.metrics import r2_score, mean_absolute_error

    print("Loading yield + weather data...")
    yield_df   = pd.read_csv(YIELD_PATH)
    weather_df = pd.read_csv(WEATHER_PATH)

    feat_df = build_features(weather_df, yield_df).dropna(subset=[TARGET_COL])
    feat_df = feat_df.sort_values("year").reset_index(drop=True)
    print(f"  {len(feat_df)} yearly samples ({feat_df['year'].min()}–{feat_df['year'].max()})")

    X = feat_df[FEATURE_COLS].values
    y = feat_df[TARGET_COL].values

    scaler  = StandardScaler()
    X_s     = scaler.fit_transform(X)

    # LOO cross-validation
    loo    = LeaveOneOut()
    cv_preds = np.zeros(len(y))
    for tr_idx, te_idx in loo.split(X_s):
        m = Ridge(alpha=1.0)
        m.fit(X_s[tr_idx], y[tr_idx])
        cv_preds[te_idx] = m.predict(X_s[te_idx])

    r2   = r2_score(y, cv_preds)
    mae_ = mean_absolute_error(y, cv_preds)
    rmse = np.sqrt(np.mean((cv_preds - y)**2))
    print(f"  LOO R²: {r2:.3f}  MAE: {mae_:,.0f}t  RMSE: {rmse:,.0f}t")

    # Final model
    final = Ridge(alpha=1.0)
    final.fit(X_s, y)

    # Residual analysis for CI
    y_hat = final.predict(X_s)
    residuals = y - y_hat
    res_std = float(np.std(residuals))

    # Feature importance (standardised)
    fi = {}
    for j, col in enumerate(FEATURE_COLS):
        fi[col] = round(float(final.coef_[j] * X_s[:, j].std()), 1)

    # Normalised feature importance for display
    fi_abs = {k: abs(v) for k, v in fi.items()}
    fi_total = sum(fi_abs.values()) + 1e-9
    fi_pct = {k: round(v/fi_total*100, 1) for k, v in fi_abs.items()}

    model_data = {
        "model":           final,
        "scaler":          scaler,
        "feature_cols":    FEATURE_COLS,
        "r2":              round(r2, 3),
        "mae_tonnes":      round(mae_, 0),
        "rmse_tonnes":     round(rmse, 0),
        "res_std":         res_std,
        "mean_yield":      round(float(np.mean(y)), 0),
        "fi_raw":          fi,
        "fi_pct":          fi_pct,
        "training_years":  feat_df["year"].tolist(),
        "cv_actuals":      y.tolist(),
        "cv_preds":        cv_preds.tolist(),
        "years":           feat_df["year"].tolist(),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)
    print(f"  Model saved → {MODEL_PATH}")
    return model_data


def predict(input_weather: dict):
    if not os.path.exists(MODEL_PATH):
        train_model()
    with open(MODEL_PATH, "rb") as f:
        m = pickle.load(f)

    features = np.array([[input_weather.get(c, 0) for c in m["feature_cols"]]])
    X_s      = m["scaler"].transform(features)
    pred     = float(m["model"].predict(X_s)[0])
    pred     = max(80000, pred)

    mae = m["mae_tonnes"]
    res_std = m.get("res_std", mae)

    return {
        "estimated_yield_tonnes": round(pred, 0),
        "range_low":              round(max(0, pred - 1.645 * res_std), 0),
        "range_high":             round(pred + 1.645 * res_std, 0),
        "ci_68_low":              round(max(0, pred - res_std), 0),
        "ci_68_high":             round(pred + res_std, 0),
        "confidence_r2":          m["r2"],
        "mean_historical_yield":  m["mean_yield"],
        "vs_historical_pct":      round((pred - m["mean_yield"]) / m["mean_yield"] * 100, 1),
        "feature_importance":     m["fi_raw"],
        "fi_pct":                 m["fi_pct"],
        "mae_tonnes":             m["mae_tonnes"],
    }


def get_historical_yields():
    if os.path.exists(EXTENDED_YIELD_PATH):
        df = pd.read_csv(EXTENDED_YIELD_PATH)
    else:
        df = pd.read_csv(YIELD_PATH)
    cols = ["year","total_yield_tonnes","yield_per_hectare","monsoon_rainfall_mm","avg_heat_stress_c","area_hectares"]
    cols = [c for c in cols if c in df.columns]
    recs = df[cols].to_dict("records")
    # tag forecasts
    for r in recs:
        r["is_forecast"] = bool(r.get("is_forecast", False)) if "is_forecast" in r else r["year"] > 2025
    return recs


def get_district_yields():
    if not os.path.exists(DISTRICT_YIELD_PATH):
        return []
    df = pd.read_csv(DISTRICT_YIELD_PATH)
    return df.to_dict("records")


def get_model_metrics():
    if not os.path.exists(MODEL_PATH):
        train_model()
    with open(MODEL_PATH, "rb") as f:
        m = pickle.load(f)
    return {
        "r2": m["r2"],
        "mae_tonnes": m["mae_tonnes"],
        "rmse_tonnes": m.get("rmse_tonnes"),
        "cv_actuals": m.get("cv_actuals", []),
        "cv_preds": m.get("cv_preds", []),
        "years": m.get("years", []),
        "fi_pct": m.get("fi_pct", {}),
    }


if __name__ == "__main__":
    train_model()
    result = predict({"monsoon_rainfall_mm": 980, "avg_heat_stress_c": 41.5,
                      "pre_monsoon_rain": 52, "winter_temp_min": 13.2})
    print(f"\nSample: {json.dumps(result, indent=2)}")
