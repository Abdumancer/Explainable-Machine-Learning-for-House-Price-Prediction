# Explainable Machine Learning for House Price Prediction 🏠🤖

**Repository Description:** An end-to-end Explainable AI (XAI) framework with a FastAPI-driven interactive web dashboard that transforms "black-box" machine learning models into transparent, trustworthy real estate valuation tools.

---

## 📖 Project Summary

Traditional machine learning models often operate as "black boxes," delivering highly accurate predictions while leaving their internal decision-making processes completely opaque. This project addresses this critical trust deficit in the real estate industry by developing an interpretable property estimation system using the Boston Housing dataset. 

We trained and benchmarked four predictive models (Linear Regression, Random Forest, XGBoost, and an Artificial Neural Network), optimized via hyperparameter tuning. To "open the black box," the architecture integrates dual Explainable AI (XAI) layers—**SHAP** (for game-theoretic, market-wide consistency) and **LIME** (for instant, local neighborhood explanations). Everything is brought together in a modern, user-friendly web interface powered by FastAPI, allowing both technical stakeholders and everyday users to interactively test "what-if" scenarios and clearly visualize exactly *why* a specific price was calculated.

---

## 🌟 Key Features

* **Multi-Model Benchmarking:** Real-time prediction comparison across 4 distinct machine learning paradigms (Baseline to Advanced).
* **Dual XAI Integration:** Side-by-side **SHAP** and **LIME** visual explanations to reveal the exact financial impact of each housing feature.
* **Production-Ready Architecture:** Lightweight FastAPI backend combined with structured endpoint routing (`/predict`, `/analytics`, `/metrics`).
* **Model Health Diagnostics:** Automatic evaluation tracking (R², MAE, RMSE) along with learning curves to visually verify model stability and prevent data memorization (overfitting).

---

## 📊 Dataset & Feature Catalog

The system evaluates 13 distinct features to predict the median value of owner-occupied homes (`MEDV`). For better domain representation, the inputs are categorized into 4 functional groups:

| Category | Technical Features | Description |
| :--- | :--- | :--- |
| **Structural** | `RM`, `AGE` | Average rooms per dwelling & proportion of historical units built prior to 1940. |
| **Location & Access** | `DIS`, `RAD`, `CHAS` | Distances to employment centers, highway accessibility index, and Charles River bounds. |
| **Environmental** | `CRIM`, `NOX`, `INDUS` | Per capita crime rate, nitric oxides concentration, and non-retail industrial land ratio. |
| **Socio-Economic** | `LSTAT`, `TAX`, `PTRATIO`, `ZN`, `B` | Lower status population ratio, property-tax rates, pupil-teacher ratio, and demographic indices. |

---

## ⚙️ Model Pipeline & Core Logic

### 1. Predictive Models
- **Linear Regression:** Used as the baseline standard assuming straight-line relationships.
- **Random Forest:** Ensemble approach averaging hundreds of virtual decision trees for stability.
- **Neural Networks (ANN):** Brain-inspired deep learner excelling at identifying intricate, hidden patterns.
- **XGBoost:** Gradient-boosted perfectionist that iteratively minimizes prediction errors step-by-step.

### 2. The XAI Layer
- **LIME (Local Explanations):** Generates a fast, model-agnostic local surrogate model around the specific property to show immediate local behavior. (The *Neighborhood Appraiser* perspective).
- **SHAP (Global/Local Consistency):** Leverages **Game Theory (Shapley Values)** to fairly distribute feature contributions starting from the global baseline price of **$22.53k**. (The *Market Master* perspective).

---

## 🛠️ Project Architecture

```text
├── app.py                # FastAPI application (Model loading, prediction & XAI API endpoints)
├── ml_pipeline.py        # Data preprocessing, pipeline training, hyperparameter tuning & evaluation
├── boston.csv            # Housing dataset file
├── requirements.txt      # Project dependencies configuration
├── saved_models/         # Saved model artifacts (.pkl/.joblib), robust scaler, and metrics.json
├── static/               # CSS styles, vanilla JS dashboard engines, and UI assets
├── templates/            # HTML templates for the dashboard UI (index, analytics, documentation)
└── results/              # Auto-generated EDA charts, evaluation curves, and interpretability outputs
