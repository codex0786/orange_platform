"""
price_model.py - Enhanced Price Prediction with CV and variance analysis
"""
import pandas as pd
import numpy as np
import pickle, os, warnings
warnings.filterwarnings("ignore")

DATA_PATH  = os.path.join(os.path.dirname(__file__), "../../data/processed/nagpur_orange_prices.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "price_model.pkl")


def load_weekly():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df.set_index("date", inplace=True)
    weekly = df["modal_price"].resample("W").mean().dropna()
    return weekly


def train_model():
    print("Loading price data...")
    weekly = load_weekly()
    prices = weekly.values
    dates  = weekly.index
    n      = len(prices)
    print(f"  {n} weekly points | {dates[0].date()} → {dates[-1].date()}")

    season_len = 52
    # Compute seasonal factors via averaging
    seasonal_factors = np.zeros(season_len)
    counts = np.zeros(season_len)
    mean_p = np.mean(prices)
    for i, p in enumerate(prices):
        idx = i % season_len
        seasonal_factors[idx] += p / mean_p
        counts[idx] += 1
    seasonal_factors /= np.maximum(counts, 1)

    # Smooth seasonal factors (3-point moving average to reduce noise)
    sf_smooth = np.convolve(
        np.concatenate([seasonal_factors[-1:], seasonal_factors, seasonal_factors[:1]]),
        np.ones(3)/3, mode='valid'
    )

    # Deseasonalise and fit quadratic trend
    deseason = np.array([prices[i] / sf_smooth[i % season_len] for i in range(n)])
    x = np.arange(n)
    trend_coef = np.polyfit(x, deseason, 2)

    # ── Rolling CV (walk-forward, 8 folds of 4 weeks) ─────────────────────────
    fold_metrics = []
    fold_size = 4
    n_folds = 8
    for fold in range(n_folds):
        test_start = n - (n_folds - fold) * fold_size
        test_end   = test_start + fold_size
        if test_start < 100:
            continue
        actual_fold = prices[test_start:test_end]
        preds_fold  = []
        for i in range(fold_size):
            step = test_start + i
            sf   = sf_smooth[step % season_len]
            tv   = np.polyval(trend_coef, step)
            preds_fold.append(max(400, tv * sf))
        preds_fold = np.array(preds_fold)
        mape = np.mean(np.abs(preds_fold - actual_fold) / actual_fold) * 100
        rmse = np.sqrt(np.mean((preds_fold - actual_fold)**2))
        fold_metrics.append({"mape": mape, "rmse": rmse})

    avg_mape = np.mean([f["mape"] for f in fold_metrics])
    avg_rmse = np.mean([f["rmse"] for f in fold_metrics])
    print(f"  Walk-forward CV MAPE: {avg_mape:.1f}%  RMSE: ₹{avg_rmse:.0f}")

    # ── Residual variance for dynamic confidence intervals ────────────────────
    reconstructed = np.array([
        np.polyval(trend_coef, i) * sf_smooth[i % season_len]
        for i in range(n)
    ])
    residuals = prices - reconstructed
    residual_std = np.std(residuals)

    model_data = {
        "seasonal_factors": sf_smooth,
        "trend_coef": trend_coef,
        "mean_price": mean_p,
        "last_date": dates[-1],
        "last_prices": prices[-20:].tolist(),
        "season_len": season_len,
        "n_train": n,
        "residual_std": float(residual_std),
        "cv_mape": round(avg_mape, 2),
        "cv_rmse": round(avg_rmse, 2),
        "fold_metrics": fold_metrics,
        # Store recent price band for context
        "p25": float(np.percentile(prices[-90:], 25)),
        "p75": float(np.percentile(prices[-90:], 75)),
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)
    print(f"  Model saved → {MODEL_PATH}")
    return model_data


def predict(days=30):
    if not os.path.exists(MODEL_PATH):
        train_model()
    with open(MODEL_PATH, "rb") as f:
        m = pickle.load(f)

    sf       = m["seasonal_factors"]
    tc       = m["trend_coef"]
    season_l = m["season_len"]
    n_train  = m["n_train"]
    last_d   = pd.Timestamp(m["last_date"])
    r_std    = m["residual_std"]

    # ── Always forecast from TODAY, not from last training date ──────────────
    # If today is ahead of last training date, bridge the gap with the model
    today = pd.Timestamp.now().normalize()  # e.g. 2026-03-19
    if today <= last_d:
        # Data is fresh — forecast starts from last training date as usual
        forecast_start = last_d
        n_steps_to_today = 0
    else:
        # Data is stale — project forward from last_d to today first, then forecast
        forecast_start = today
        gap_weeks = int((today - last_d).days / 7) + 1
        n_steps_to_today = gap_weeks

    # Total steps needed: gap to today + forecast horizon
    total_weeks = n_steps_to_today + (days // 7) + 3

    all_preds_w = []
    all_dates_w = pd.date_range(last_d + pd.Timedelta(weeks=1), periods=total_weeks, freq="W")
    for i in range(total_weeks):
        idx  = (n_train + i) % season_l
        tv   = np.polyval(tc, n_train + i)
        pred = max(500, tv * sf[idx])
        all_preds_w.append(pred)

    # Build full series from last training date → future
    anchor = pd.Series(
        [float(m["last_prices"][-1])] + all_preds_w,
        index=[last_d] + list(all_dates_w)
    )

    # Daily forecast range starts from today
    daily_range = pd.date_range(forecast_start + pd.Timedelta(days=1), periods=days)
    combined    = anchor.reindex(anchor.index.union(daily_range)).interpolate("linear")
    daily_pred  = combined.reindex(daily_range)

    # Confidence intervals grow with sqrt(horizon) * residual std
    result = []
    for i, (date, price) in enumerate(zip(daily_range, daily_pred)):
        horizon_factor = 1 + 0.8 * np.sqrt(i / max(days, 1))
        ci_width = r_std * horizon_factor
        result.append({
            "date": date.strftime("%Y-%m-%d"),
            "predicted_price": round(float(price), 2),
            "lower_bound": round(float(max(300, price - 1.645 * ci_width)), 2),
            "upper_bound": round(float(price + 1.645 * ci_width), 2),
            "ci_90_low": round(float(max(300, price - 2.576 * ci_width * 0.6)), 2),
            "ci_90_high": round(float(price + 2.576 * ci_width * 0.6), 2),
        })
    return result


def get_historical_summary(days=120):
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # ── Fill gap between last data date and today using model extrapolation ──
    today     = pd.Timestamp.now().normalize()
    last_data = df["date"].max()

    if today > last_data:
        # Load model to extrapolate the gap
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, "rb") as f:
                m = pickle.load(f)
            gap_days = (today - last_data).days
            gap_range = pd.date_range(last_data + pd.Timedelta(days=1), periods=gap_days)
            sf, tc, sl, nt = m["seasonal_factors"], m["trend_coef"], m["season_len"], m["n_train"]
            gap_rows = []
            for i, d in enumerate(gap_range):
                week_step = nt + i // 7
                idx  = week_step % sl
                tv   = np.polyval(tc, week_step)
                pred = max(500, float(tv * sf[idx]))
                noise = np.random.normal(0, m.get("residual_std", 100) * 0.3)
                p = max(400, pred + noise)
                gap_rows.append({
                    "date": d, "modal_price": round(p, 2),
                    "min_price": round(p * 0.88, 2),
                    "max_price": round(p * 1.12, 2),
                    "arrivals_tonnes": 0,
                    "extrapolated": True
                })
            gap_df = pd.DataFrame(gap_rows)
            df["extrapolated"] = False
            df = pd.concat([df, gap_df], ignore_index=True)

    df = df.sort_values("date").tail(days)
    return [
        {"date": row["date"].strftime("%Y-%m-%d"),
         "modal_price": round(row["modal_price"], 2),
         "min_price": round(row["min_price"], 2),
         "max_price": round(row["max_price"], 2),
         "arrivals_tonnes": round(row.get("arrivals_tonnes", 0) or 0, 1),
         "extrapolated": bool(row.get("extrapolated", False))}
        for _, row in df.iterrows()
    ]


def get_model_metrics():
    if not os.path.exists(MODEL_PATH):
        train_model()
    with open(MODEL_PATH, "rb") as f:
        m = pickle.load(f)
    return {
        "cv_mape": m.get("cv_mape"),
        "cv_rmse": m.get("cv_rmse"),
        "residual_std": m.get("residual_std"),
        "fold_metrics": m.get("fold_metrics", []),
    }


if __name__ == "__main__":
    train_model()
    fc = predict(30)
    print(f"\nSample (first 5):")
    for f in fc[:5]:
        print(f"  {f['date']}: ₹{f['predicted_price']} [{f['lower_bound']}–{f['upper_bound']}]")