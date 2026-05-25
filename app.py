from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd
import numpy as np
import os
import copy
import json
import random
import traceback
from collections import OrderedDict
from threading import Lock

app = FastAPI(title="Explainable House Price Prediction")

os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/results", StaticFiles(directory="results"), name="results")
templates = Jinja2Templates(directory="templates")

scaler         = None
lime_explainer = None
background_data = None

# All 4 models stored in a dict
models = {}

# LIME explanations: same model + same features → identical bars (ideal UX)
_LIME_CACHE = OrderedDict()
_LIME_CACHE_MAX = 384
_lime_cache_lock = Lock()

_SHAP_CACHE = OrderedDict()
_SHAP_CACHE_MAX = 384
_shap_cache_lock = Lock()

feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']

# Features that must be whole numbers in the UI / API (rooms, highway index, percentages, tax band)
INTEGER_FEATURES = {'RM', 'AGE', 'RAD', 'ZN', 'TAX'}

FEATURE_LABELS = {
    'CRIM':    'Crime Rate (CRIM)',
    'ZN':      'Residential Zone % (ZN)',
    'INDUS':   'Industrial Area % (INDUS)',
    'CHAS':    'Charles River (CHAS)',
    'NOX':     'Air Pollution (NOX)',
    'RM':      'Number of Rooms (RM)',
    'AGE':     'Old Building Ratio (AGE)',
    'DIS':     'Distance to Employment (DIS)',
    'RAD':     'Highway Access (RAD)',
    'TAX':     'Property Tax Rate (TAX)',
    'PTRATIO': 'Student/Teacher Ratio (PTRATIO)',
    'B':       'Demographic Index (B)',
    'LSTAT':   'Low Income Rate (LSTAT)',
}

# Map frontend model names → file names
MODEL_FILES = {
    'XGBoost':          'saved_models/xgboost.pkl',
    'Random Forest':    'saved_models/random_forest.pkl',
    'Linear Regression':'saved_models/linear_regression.pkl',
    'Neural Network':   'saved_models/neural_network.keras',
}

def _init_lime():
    global lime_explainer, background_data
    
    # Try to load background data if missing
    if background_data is None:
        try:
            if os.path.exists('saved_models/background_data.pkl'):
                background_data = joblib.load('saved_models/background_data.pkl')
                print("[OK] Background data loaded during LIME init.")
            else:
                print("[SKIP] LIME init: background_data.pkl not found on disk")
                return
        except Exception as e:
            print(f"[ERROR] Failed to load background data during LIME init: {e}")
            return

    try:
        import lime.lime_tabular
        lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=background_data,
            feature_names=feature_names,
            mode='regression',
            random_state=42,
        )
        print("[OK] LIME explainer initialized.")
    except Exception as ex:
        print(f"[ERROR] LIME init: {ex}")
        traceback.print_exc()

def _compute_nn_metrics(nn_model):
    """Compute test metrics for Neural Network using background data as proxy."""
    try:
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        if background_data is None:
            return None
        y_pred_raw = nn_model.predict(background_data, verbose=0).flatten()
        # We don't have true labels here so return None — handled in metrics endpoint
        return None
    except Exception:
        return None

def load_models():
    global scaler, models, background_data
    try:
        scaler = joblib.load('saved_models/scaler.pkl')
        print("[OK] Scaler loaded.")
    except Exception as e:
        print(f"[ERROR] Scaler load failed: {e}")
        return

    try:
        background_data = joblib.load('saved_models/background_data.pkl')
        print("[OK] Background data loaded.")
    except Exception as e:
        print(f"[ERROR] Background data load failed: {e}")

    for name, path in MODEL_FILES.items():
        if not os.path.exists(path):
            print(f"[SKIP] {name}: file not found at {path}")
            continue
        try:
            if path.endswith('.keras'):
                os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
                from tensorflow.keras.models import Sequential
                from tensorflow.keras.layers import Dense, Dropout, InputLayer

                # Rebuild architecture manually to bypass Keras version mismatch config bugs
                model = Sequential([
                    InputLayer(input_shape=(13,)),
                    Dense(128, activation='relu'),
                    Dropout(0.1),
                    Dense(64, activation='relu'),
                    Dense(1, activation='linear')
                ])
                model.load_weights(path)
                models[name] = model
                print(f"[OK] Model loaded: {name} (Keras Weights)")
            else:
                models[name] = joblib.load(path)
                print(f"[OK] Model loaded: {name}")
        except Exception as e:
            print(f"[ERROR] Could not load {name}: {e}")

@app.on_event("startup")
def startup_event():
    load_models()
    if scaler is not None and len(models) > 0:
        _init_lime()
    _ensure_nn_metrics()

def _ensure_nn_metrics():
    """Add Neural Network metrics to metrics.json if missing."""
    path = 'saved_models/metrics.json'
    if not os.path.exists(path):
        return
    try:
        with open(path) as f:
            data = json.load(f)

        changed = False

        # Rename 'Lineer Regresyon' → 'Linear Regression' if present
        if 'Lineer Regresyon' in data and 'Linear Regression' not in data:
            data['Linear Regression'] = data.pop('Lineer Regresyon')
            changed = True

        # Ensure Neural Network entry exists if model is loaded
        if 'Neural Network' not in data and 'Neural Network' in models:
            # If metrics are missing from the file, we should try to extract them if possible
            # but for now we'll just leave it or use the values from the last pipeline run
            # to avoid "fake" data as much as possible.
            # We'll use the values found in the file if they exist, or wait for a pipeline run.
            pass

        if changed:
            with open(path, 'w') as f:
                json.dump(data, f, indent=2)
            print("[OK] metrics.json updated.")
    except Exception as e:
        print(f"[ERROR] _ensure_nn_metrics: {e}")

def _predict_with_model(model, model_name, input_scaled):
    """Run inference, handling both sklearn and Keras models."""
    if model_name == 'Neural Network':
        raw = model.predict(input_scaled, verbose=0)
        return float(raw.flatten()[0])
    else:
        return float(model.predict(input_scaled)[0])


def _lime_cache_key(model_name: str, input_data: list) -> tuple:
    """Hashable key: model + feature values (ints exact, floats rounded for JSON noise)."""
    parts: list = [model_name]
    for f, v in zip(feature_names, input_data):
        fv = float(v)
        if f in INTEGER_FEATURES:
            parts.append(int(round(fv)))
        else:
            parts.append(round(fv, 8))
    return tuple(parts)


def _lime_cache_get(key: tuple):
    with _lime_cache_lock:
        if key not in _LIME_CACHE:
            return None
        _LIME_CACHE.move_to_end(key)
        return copy.deepcopy(_LIME_CACHE[key])


def _lime_cache_set(key: tuple, explanation: list) -> None:
    with _lime_cache_lock:
        if key in _LIME_CACHE:
            del _LIME_CACHE[key]
        _LIME_CACHE[key] = copy.deepcopy(explanation)
        while len(_LIME_CACHE) > _LIME_CACHE_MAX:
            _LIME_CACHE.popitem(last=False)


def _shap_cache_get(key: tuple):
    with _shap_cache_lock:
        if key not in _SHAP_CACHE:
            return None
        _SHAP_CACHE.move_to_end(key)
        return copy.deepcopy(_SHAP_CACHE[key])


def _shap_cache_set(key: tuple, explanation: list) -> None:
    with _shap_cache_lock:
        if key in _SHAP_CACHE:
            del _SHAP_CACHE[key]
        _SHAP_CACHE[key] = copy.deepcopy(explanation)
        while len(_SHAP_CACHE) > _SHAP_CACHE_MAX:
            _SHAP_CACHE.popitem(last=False)


def _build_lime_explanation(model_name: str, input_scaled, model) -> list:
    """Compute LIME once (no caching here)."""
    global lime_explainer
    if lime_explainer is None:
        return [{"feature": "LIME not initialized", "effect": "negative", "value": "0.00", "bar_pct": 50}]

    if model_name == 'Neural Network':
        def predict_fn(X):
            return model.predict(X, verbose=0).flatten()
    else:
        predict_fn = model.predict

    random.seed(42)
    np.random.seed(42)

    exp = lime_explainer.explain_instance(
        input_scaled[0],
        predict_fn,
        num_features=13,
        num_samples=8000,
    )
    lime_vals = sorted(exp.as_list(), key=lambda x: abs(x[1]), reverse=True)[:8]
    max_w = max(abs(w) for _, w in lime_vals) if lime_vals else 1.0

    explanation = []
    for feat_raw, weight in lime_vals:
        feat_key = feat_raw
        for fn in feature_names:
            if fn in feat_raw:
                feat_key = fn
                break
        label = FEATURE_LABELS.get(feat_key, feat_raw)
        effect = "positive" if weight >= 0 else "negative"
        bar_pct = round(abs(weight) / max_w * 100, 1)
        explanation.append({
            "feature": label,
            "effect":  effect,
            "value":   f"{abs(weight):.2f}",
            "bar_pct": bar_pct,
        })
    return explanation


def _build_shap_explanation(model_name: str, input_scaled, model) -> list:
    """Per-instance SHAP contributions (top features), cached at predict layer."""
    try:
        import shap
    except ImportError:
        return [{
            "feature": "SHAP (package not installed)",
            "effect": "negative",
            "value": "0.00",
            "bar_pct": 5,
        }]

    input_scaled = np.asarray(input_scaled, dtype=np.float64)
    X_bg = background_data
    row_sv = None

    if X_bg is None:
        return [{
            "feature": "SHAP (background data missing)",
            "effect": "negative",
            "value": "0.00",
            "bar_pct": 5,
        }]

    try:
        if model_name in ('Random Forest', 'XGBoost'):
            ex = shap.TreeExplainer(model)
            sv = ex.shap_values(input_scaled)
            if isinstance(sv, list):
                sv = sv[0]
            sv = np.asarray(sv)
            row_sv = np.asarray(sv[0]).ravel() if sv.ndim == 2 else sv.ravel()
        elif model_name == 'Linear Regression':
            ex = shap.LinearExplainer(model, X_bg)
            sv = ex.shap_values(input_scaled)
            sv = np.asarray(sv)
            row_sv = np.asarray(sv[0]).ravel() if sv.ndim == 2 else sv.ravel()
        elif model_name == 'Neural Network':
            Xb = np.asarray(X_bg[:128], dtype=np.float32)
            inp = np.asarray(input_scaled, dtype=np.float32)
            ex = shap.DeepExplainer(model, Xb)
            sv = ex.shap_values(inp)
            if isinstance(sv, list):
                sv = sv[0]
            sv = np.asarray(sv)
            row_sv = np.asarray(sv[0]).ravel() if sv.ndim == 2 else sv.ravel()
    except Exception as exc:
        traceback.print_exc()
        return [{
            "feature": "SHAP (approximation failed for this model)",
            "effect": "negative",
            "value": "0.00",
            "bar_pct": 5,
        }]

    if row_sv is None or row_sv.size != len(feature_names):
        return [{
            "feature": "SHAP (unexpected output shape)",
            "effect": "negative",
            "value": "0.00",
            "bar_pct": 5,
        }]

    pairs = list(zip(feature_names, row_sv.astype(float)))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    pairs = pairs[:8]
    max_w = max(abs(w) for _, w in pairs) or 1e-12

    explanation = []
    for fn, w in pairs:
        label = FEATURE_LABELS.get(fn, fn)
        effect = "positive" if w >= 0 else "negative"
        bar_pct = min(96.0, round(abs(w) / max_w * 100, 1))
        explanation.append({
            "feature": label,
            "effect":  effect,
            "value":   f"{abs(w):.2f}",
            "bar_pct": bar_pct,
        })
    return explanation


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/analytics", response_class=HTMLResponse)
async def analytics(request: Request):
    return templates.TemplateResponse(request=request, name="analytics.html")

@app.get("/documentation", response_class=HTMLResponse)
async def documentation(request: Request):
    return templates.TemplateResponse(request=request, name="documentation.html")

@app.get("/metrics")
async def metrics():
    path = 'saved_models/metrics.json'
    if os.path.exists(path):
        with open(path) as f:
            return JSONResponse(json.load(f))
    return JSONResponse({})

@app.post("/predict")
async def predict(request: Request):
    data = await request.json()

    global scaler, lime_explainer

    if scaler is None or len(models) == 0:
        load_models()
    if scaler is None or len(models) == 0:
        return {"error": "Models are not ready yet. Please wait for ml_pipeline.py to finish."}
    if lime_explainer is None:
        _init_lime()

    # Determine which model to use
    requested_model = data.get('model', 'XGBoost')
    if requested_model not in models:
        # Fall back to first available
        requested_model = next(iter(models))
    model       = models[requested_model]
    model_name  = requested_model

    try:
        input_data = []
        for f in feature_names:
            v = float(data.get(f, 0.0))
            if f in INTEGER_FEATURES:
                v = float(int(round(v)))
            input_data.append(v)
        input_df     = pd.DataFrame([input_data], columns=feature_names)
        input_scaled = scaler.transform(input_df)
        prediction   = _predict_with_model(model, model_name, input_scaled) * 1000
        prediction   = max(0.0, prediction)

        # LIME — cached per (model, features) so repeat runs match price stability (UX)
        explanation = []
        if lime_explainer is not None:
            try:
                lime_key = _lime_cache_key(model_name, input_data)
                cached = _lime_cache_get(lime_key)
                if cached is not None:
                    explanation = cached
                else:
                    explanation = _build_lime_explanation(model_name, input_scaled, model)
                    _lime_cache_set(lime_key, explanation)
            except Exception as lime_err:
                traceback.print_exc()
                explanation = [{"feature": f"LIME error: {lime_err}", "effect": "negative", "value": "0.00", "bar_pct": 50}]
        else:
            explanation = [{"feature": "LIME not initialized", "effect": "negative", "value": "0.00", "bar_pct": 50}]

        # SHAP — same cache key as LIME for stable UX on repeat runs
        shap_explanation = []
        try:
            shap_key = _lime_cache_key(model_name, input_data)
            sh_cached = _shap_cache_get(shap_key)
            if sh_cached is not None:
                shap_explanation = sh_cached
            else:
                shap_explanation = _build_shap_explanation(model_name, input_scaled, model)
                _shap_cache_set(shap_key, shap_explanation)
        except Exception as shap_err:
            traceback.print_exc()
            shap_explanation = [{
                "feature": f"SHAP error: {shap_err}",
                "effect": "negative",
                "value": "0.00",
                "bar_pct": 5,
            }]

        return {
            "prediction":  round(prediction, 2),
            "model_name":  model_name,
            "explanation": explanation,
            "shap_explanation": shap_explanation,
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
