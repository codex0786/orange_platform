"""
app.py - Nagpur Orange Supply Chain Intelligence Platform v2.0
Endpoints:
  POST /api/predict-price
  POST /api/predict-yield
  POST /api/grade-quality
  GET  /api/historical
  GET  /api/health
  GET  /api/benchmarks        ← NEW: model accuracy comparison
  GET  /api/vidarbha-region   ← NEW: all district data
  GET  /api/vidarbha-weather  ← NEW: district weather
"""
import os, sys, json, traceback
from flask import Flask, request, jsonify, send_from_directory

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from backend.models.price_model  import predict as price_predict, get_historical_summary, train_model as train_price, get_model_metrics as price_metrics
from backend.models.yield_model  import predict as yield_predict, get_historical_yields, train_model as train_yield, get_district_yields, get_model_metrics as yield_metrics
from backend.models.quality_model import grade_image, grade_demo

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
DATA_DIR     = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data/processed")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="/static")


@app.after_request
def cors(response):
    response.headers.update({
        "Access-Control-Allow-Origin":  "*",
        "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
    })
    return response

@app.route("/api/<path:path>", methods=["OPTIONS"])
def preflight(path): return jsonify({}), 200

@app.route("/")
def index(): return send_from_directory(FRONTEND_DIR, "dashboard.html")

@app.route("/<path:fn>")
def static_file(fn): return send_from_directory(FRONTEND_DIR, fn)


# ── HEALTH ────────────────────────────────────────────────────────────────────
@app.route("/api/health")
def health():
    return jsonify({"status":"ok","version":"2.0.0",
                    "platform":"Nagpur Orange Supply Chain AI",
                    "modules":["price","yield","quality","benchmarks","vidarbha"]})


# ── PRICE PREDICTION ──────────────────────────────────────────────────────────
@app.route("/api/predict-price", methods=["POST"])
def predict_price():
    try:
        body = request.get_json(silent=True) or {}
        days = min(int(body.get("days", 30)), 90)
        return jsonify({"success":True,
                        "forecast": price_predict(days),
                        "historical": get_historical_summary(),
                        "metrics": price_metrics(),
                        "unit":"INR/quintal","market":"Nagpur Mandi","forecast_days":days})
    except Exception as e:
        traceback.print_exc(); return jsonify({"success":False,"error":str(e)}), 500


# ── YIELD FORECAST ────────────────────────────────────────────────────────────
@app.route("/api/predict-yield", methods=["POST"])
def predict_yield():
    try:
        body = request.get_json(silent=True) or {}
        inp  = {k: float(body.get(k, d)) for k, d in [
            ("monsoon_rainfall_mm",950), ("avg_heat_stress_c",41.0),
            ("pre_monsoon_rain",50),     ("winter_temp_min",13.5)
        ]}
        return jsonify({"success":True,
                        "prediction": yield_predict(inp),
                        "historical": get_historical_yields(),
                        "district_data": get_district_yields(),
                        "inputs_used": inp, "unit":"metric tonnes"})
    except Exception as e:
        traceback.print_exc(); return jsonify({"success":False,"error":str(e)}), 500


# ── QUALITY GRADING ───────────────────────────────────────────────────────────
@app.route("/api/grade-quality", methods=["POST"])
def grade_quality():
    try:
        body = request.get_json(silent=True) or {}
        if body.get("demo") or request.form.get("demo"):
            return jsonify({"success":True,"mode":"demo","result":grade_demo()})
        if "image" not in request.files:
            return jsonify({"success":False,"error":"No image provided"}), 400
        raw = request.files["image"].read()
        if not raw:
            return jsonify({"success":False,"error":"Empty file"}), 400
        result = grade_image(raw)
        if "error" in result:
            return jsonify({"success":False,"error":result["error"]}), 400
        return jsonify({"success":True,"mode":"image","result":result})
    except Exception as e:
        traceback.print_exc(); return jsonify({"success":False,"error":str(e)}), 500


# ── HISTORICAL ────────────────────────────────────────────────────────────────
@app.route("/api/historical")
def historical():
    try:
        return jsonify({"success":True,
                        "price_history":get_historical_summary(),
                        "yield_history":get_historical_yields()})
    except Exception as e:
        return jsonify({"success":False,"error":str(e)}), 500


# ── MODEL BENCHMARKS ──────────────────────────────────────────────────────────
@app.route("/api/benchmarks")
def benchmarks():
    try:
        bench_path = os.path.join(DATA_DIR, "model_benchmarks.json")
        if os.path.exists(bench_path):
            with open(bench_path) as f:
                data = json.load(f)
        else:
            data = {}
        # Attach live CV metrics
        data["price_live"] = price_metrics()
        data["yield_live"] = yield_metrics()
        return jsonify({"success":True,"data":data})
    except Exception as e:
        traceback.print_exc(); return jsonify({"success":False,"error":str(e)}), 500


# ── VIDARBHA REGION ───────────────────────────────────────────────────────────
@app.route("/api/vidarbha-region")
def vidarbha_region():
    try:
        import pandas as pd
        dp = os.path.join(DATA_DIR, "vidarbha_district_yields.csv")
        if os.path.exists(dp):
            df = pd.read_csv(dp)
            district_summary = []
            for dist in df["district"].unique():
                sub = df[df["district"] == dist].sort_values("year")
                latest = sub.iloc[-1]
                district_summary.append({
                    "district": dist,
                    "latest_year": int(latest["year"]),
                    "total_yield_tonnes": round(float(latest["total_yield_tonnes"]), 0),
                    "area_hectares": int(latest["area_hectares"]),
                    "yield_per_hectare": round(float(latest["yield_per_hectare"]), 2),
                    "monsoon_rainfall_mm": round(float(latest["monsoon_rainfall_mm"]), 1),
                    "trend_5yr": round(float((sub.tail(5)["total_yield_tonnes"].mean() - sub.head(5)["total_yield_tonnes"].mean()) / sub.head(5)["total_yield_tonnes"].mean() * 100), 1),
                    "all_years": sub[["year","total_yield_tonnes","area_hectares"]].to_dict("records"),
                })
            return jsonify({"success":True,"districts":district_summary})
        return jsonify({"success":False,"error":"District data not generated yet"}), 404
    except Exception as e:
        traceback.print_exc(); return jsonify({"success":False,"error":str(e)}), 500


@app.route("/api/vidarbha-weather")
def vidarbha_weather():
    try:
        import pandas as pd
        wp = os.path.join(DATA_DIR, "vidarbha_weather_all_districts.csv")
        if os.path.exists(wp):
            df = pd.read_csv(wp)
            year = request.args.get("year", type=int, default=int(df["year"].max()))
            filtered = df[df["year"] == year]
            return jsonify({"success":True,"year":year,
                            "data":filtered.to_dict("records"),
                            "years":sorted(df["year"].unique().tolist())})
        return jsonify({"success":False,"error":"Weather data not found"}), 404
    except Exception as e:
        return jsonify({"success":False,"error":str(e)}), 500


# ── STARTUP ───────────────────────────────────────────────────────────────────
def warm_up():
    print("\n🟠 Nagpur Orange Supply Chain AI v2.0")
    for label, path, trainer in [
        ("Price model",  "backend/models/price_model.pkl",  train_price),
        ("Yield model",  "backend/models/yield_model.pkl",  train_yield),
    ]:
        full_path = os.path.join(os.path.dirname(__file__), path.split("/",2)[-1])
        if not os.path.exists(full_path):
            print(f"  Training {label}...")
            trainer()
        else:
            print(f"  {label}: cached ✓")
    print("  Quality grading: ready ✓")
    print("✅ All systems ready → http://localhost:5000\n")


if __name__ == "__main__":
    warm_up()
    app.run(debug=True, port=5000, host="0.0.0.0")
