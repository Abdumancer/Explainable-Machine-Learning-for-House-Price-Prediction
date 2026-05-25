import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from scikeras.wrappers import KerasRegressor

import shap
import lime
import lime.lime_tabular
from skopt import BayesSearchCV

# Create results directories
os.makedirs('results/eda', exist_ok=True)
os.makedirs('results/evaluation', exist_ok=True)
os.makedirs('results/interpretability', exist_ok=True)
os.makedirs('results/tuning', exist_ok=True)

# 1. Data Preprocessing & Analysis
print("Loading data...")
df = pd.read_csv('boston.csv')

print("Generating exploratory data analysis plots...")
plt.figure(figsize=(12, 10))
sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('results/eda/correlation_matrix.png')
plt.close()

plt.figure(figsize=(8, 6))
sns.histplot(df['MEDV'], bins=50, kde=True)
plt.title('Distribution of Housing Prices (MEDV)')
plt.tight_layout()
plt.savefig('results/eda/price_distribution.png')
plt.close()



X = df.drop('MEDV', axis=1)
y = df['MEDV']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns)

# 2. Train Base Models
print("\n--- Training Base Models with 5-Fold CV ---")
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100, max_depth=None, min_samples_split=2),
    'XGBoost': xgb.XGBRegressor(random_state=42, n_estimators=100, max_depth=6, learning_rate=0.3, subsample=1.0)
}

base_results = {}
cv = KFold(n_splits=5, shuffle=True, random_state=42)

tuning_keys = {
    'Random Forest': ['n_estimators', 'max_depth', 'min_samples_split'],
    'XGBoost': ['n_estimators', 'max_depth', 'learning_rate', 'subsample']
}

for name, model in models.items():
    print(f"\nTraining Base Model: {name}")
    if name in tuning_keys:
        params = {k: model.get_params().get(k) for k in tuning_keys[name]}
        print(f"Base Parameters: {params}")
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='neg_mean_squared_error')
    cv_rmse = np.sqrt(-cv_scores).mean()
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    base_results[name] = {
        'CV_RMSE_Mean': cv_rmse,
        'Test_RMSE': np.sqrt(mean_squared_error(y_test, preds)),
        'Test_MAE': mean_absolute_error(y_test, preds),
        'Test_R2': r2_score(y_test, preds)
    }

# Neural Network Base
def build_nn_model(dropout_rate=0.2, neurons=64):
    model = Sequential([
        Dense(neurons, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dropout(dropout_rate),
        Dense(neurons//2, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

nn_cv_scores = []
for train_idx, val_idx in cv.split(X_train_scaled):
    X_train_fold, X_val_fold = X_train_scaled[train_idx], X_train_scaled[val_idx]
    y_train_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]
    model_fold = build_nn_model()
    early_stop_fold = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model_fold.fit(X_train_fold, y_train_fold, validation_data=(X_val_fold, y_val_fold), epochs=100, batch_size=32, callbacks=[early_stop_fold], verbose=0)
    fold_preds = model_fold.predict(X_val_fold).flatten()
    nn_cv_scores.append(mean_squared_error(y_val_fold, fold_preds))

nn_cv_rmse = np.sqrt(np.mean(nn_cv_scores))

print("\nTraining Base Model: Neural Network")
print("Base Parameters: {'model__dropout_rate': 0.2, 'model__neurons': 64, 'batch_size': 32, 'epochs': 100}")
nn_base = build_nn_model()
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
nn_base.fit(X_train_scaled, y_train, validation_split=0.2, epochs=100, batch_size=32, callbacks=[early_stop], verbose=0)
nn_preds = nn_base.predict(X_test_scaled).flatten()

base_results['Neural Network'] = {
    'CV_RMSE_Mean': nn_cv_rmse,
    'Test_RMSE': np.sqrt(mean_squared_error(y_test, nn_preds)),
    'Test_MAE': mean_absolute_error(y_test, nn_preds),
    'Test_R2': r2_score(y_test, nn_preds)
}

base_results_df = pd.DataFrame(base_results).T
print("Base Model Results:\n", base_results_df)

base_results_df[['CV_RMSE_Mean', 'Test_RMSE']].plot(kind='bar', figsize=(10, 6))
plt.title('Base Models: Cross-Validation vs Test RMSE')
plt.ylabel('RMSE Value')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('results/evaluation/base_models_cv_comparison.png')
plt.close()

# 3. Hyperparameter Tuning (Random vs Bayesian across ALL models)
print("\n--- Hyperparameter Tuning: Random vs Bayes Optimization ---")
tuned_models = {}
tuned_results = {}
tuning_stats = []

rf_param_grid = {'n_estimators': [50, 100, 200], 'max_depth': [None, 5, 10, 20], 'min_samples_split': [2, 5, 10]}
xgb_param_grid = {'n_estimators': [50, 100, 200], 'max_depth': [3, 5, 7], 'learning_rate': [0.01, 0.05, 0.1], 'subsample': [0.8, 1.0]}
nn_param_grid = {'model__dropout_rate': [0.1, 0.2, 0.3], 'model__neurons': [32, 64, 128], 'batch_size': [16, 32], 'epochs': [50, 100]}

nn_regressor = KerasRegressor(model=build_nn_model, verbose=0)

search_spaces = {
    'Random Forest': (RandomForestRegressor(random_state=42), rf_param_grid),
    'XGBoost': (xgb.XGBRegressor(random_state=42), xgb_param_grid),
    'Neural Network': (nn_regressor, nn_param_grid)
}

for model_name, (base_estimator, param_grid) in search_spaces.items():
    print(f"\nOptimizing {model_name}...")
    
    # 1. Randomized Search
    print("  Running RandomizedSearchCV...")
    rs_start = time.time()
    rs = RandomizedSearchCV(base_estimator, param_grid, n_iter=10, cv=3, scoring='neg_mean_squared_error', random_state=42, n_jobs=1)
    rs.fit(X_train_scaled, y_train)
    rs_time = time.time() - rs_start
    rs_rmse = np.sqrt(-rs.best_score_)
    print(f"  -> RandomSearch Best Params: {rs.best_params_}")
    
    # 2. Bayesian Optimization (optional — skopt search space can be picky; always have RandomSearch fallback)
    print("  Running BayesSearchCV...")
    bs_start = time.time()
    best_model = rs.best_estimator_
    bs_time = np.nan
    bs_rmse = np.nan
    try:
        bs = BayesSearchCV(
            base_estimator, param_grid, n_iter=10, cv=3,
            scoring='neg_mean_squared_error', random_state=42, n_jobs=1,
        )
        bs.fit(X_train_scaled, y_train)
        bs_time = time.time() - bs_start
        bs_rmse = np.sqrt(-bs.best_score_)
        print(f"  -> BayesSearch Best Params: {bs.best_params_}")
        # neg_mean_squared_error: higher (less negative) is better
        if bs.best_score_ > rs.best_score_:
            best_model = bs.best_estimator_
    except Exception as e:
        print(f"  BayesSearchCV failed for {model_name}: {e}. Using RandomSearch model.")

    tuning_stats.append({
        'Model': model_name,
        'RandomSearch_RMSE': rs_rmse,
        'BayesSearch_RMSE': bs_rmse,
        'RandomSearch_Time': rs_time,
        'BayesSearch_Time': bs_time
    })
    
    tuned_models[model_name] = best_model

tuned_models['Linear Regression'] = models['Linear Regression']

tuning_stats_df = pd.DataFrame(tuning_stats)
print("\nOptimization Comparison:\n", tuning_stats_df)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
tuning_stats_df.plot(x='Model', y=['RandomSearch_RMSE', 'BayesSearch_RMSE'], kind='bar', ax=axes[0], color=['skyblue', 'salmon'])
axes[0].set_title('RMSE: RandomSearch vs BayesSearch')
axes[0].set_ylabel('CV RMSE')
axes[0].tick_params(axis='x', rotation=0)

tuning_stats_df.plot(x='Model', y=['RandomSearch_Time', 'BayesSearch_Time'], kind='bar', ax=axes[1], color=['skyblue', 'salmon'])
axes[1].set_title('Time Taken: RandomSearch vs BayesSearch')
axes[1].set_ylabel('Seconds')
axes[1].tick_params(axis='x', rotation=0)
plt.tight_layout()
plt.savefig('results/tuning/optimization_comparison_methods.png')
plt.close()

# Evaluate Tuned Models on Test Set
for name, model in tuned_models.items():
    preds = model.predict(X_test_scaled).flatten() if name == 'Neural Network' else model.predict(X_test_scaled)
    tuned_results[name] = {
        'Test_RMSE': np.sqrt(mean_squared_error(y_test, preds)),
        'Test_MAE': mean_absolute_error(y_test, preds),
        'Test_R2': r2_score(y_test, preds)
    }

tuned_results_df = pd.DataFrame(tuned_results).T

# 4. Final Comparison
comparison_df = pd.DataFrame({
    'Base_RMSE': base_results_df['Test_RMSE'],
    'Tuned_RMSE': tuned_results_df['Test_RMSE']
}).reset_index().rename(columns={'index': 'Model'})

print("\n--- Apples-to-Apples Comparison (Test RMSE) ---")
print(comparison_df.to_string(index=False))

comparison_df.set_index('Model').plot(kind='bar', figsize=(10, 6), color=['salmon', 'lightgreen'])
plt.title('Model Performance: Base vs Tuned (Test RMSE)')
plt.ylabel('RMSE (Lower is Better)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('results/evaluation/base_vs_tuned_rmse.png')
plt.close()

print("\n--- Final Tuned Models Results ---")
print(tuned_results_df)

champion_name = tuned_results_df['Test_RMSE'].idxmin()
print(f"\n*** Champion Model is: {champion_name} ***")

# 5. Interpretability & Diagnostics for ALL Tuned Models
print("\nGenerating Interpretability and Diagnostic plots for ALL models...")

for name, model in tuned_models.items():
    print(f"\n  Processing diagnostics for Final Tuned {name}...")
    try:
        if name in tuning_keys:
            params = {k: model.get_params().get(k) for k in tuning_keys[name]}
            print(f"  Final Parameters: {params}")
        elif name == 'Neural Network':
            params = {k: model.get_params().get(k) for k in ['model__dropout_rate', 'model__neurons', 'batch_size', 'epochs']}
            print(f"  Final Parameters: {params}")
    except:
        pass
    safe_name = name.replace(' ', '_').lower()
    
    # 1. SHAP
    if name in ['Random Forest', 'XGBoost']:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_scaled_df)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test_scaled_df, show=False)
        plt.tight_layout()
        plt.savefig(f'results/interpretability/{safe_name}_shap_summary.png')
        plt.close()
    elif name == 'Linear Regression':
        explainer = shap.LinearExplainer(model, X_train_scaled_df)
        shap_values = explainer.shap_values(X_test_scaled_df)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test_scaled_df, show=False)
        plt.tight_layout()
        plt.savefig(f'results/interpretability/{safe_name}_shap_summary.png')
        plt.close()
    elif name == 'Neural Network':
        print(f"    Generating SHAP for {name} (extracting raw Keras model)...")
        try:
            # Extract raw keras model from the scikeras wrapper
            raw_model = model.model_
            explainer = shap.DeepExplainer(raw_model, X_train_scaled[:100])
            shap_values = explainer.shap_values(X_test_scaled)
            
            if isinstance(shap_values, list):
                sv = shap_values[0]
            else:
                sv = shap_values
                
            # FIX: SHAP DeepExplainer often returns a 3D array for regression
            if len(sv.shape) == 3 and sv.shape[2] == 1:
                sv = sv.reshape(sv.shape[0], sv.shape[1])
                
            plt.figure(figsize=(10, 8))
            shap.summary_plot(sv, X_test_scaled_df, show=False)
            plt.tight_layout()
            plt.savefig(f'results/interpretability/{safe_name}_shap_summary.png')
            plt.close()
        except Exception as e:
            print(f"    Failed to run SHAP for {name}: {e}")

    # 2. LIME
    def make_predict_fn(current_model, model_name):
        def predict_fn(x):
            return current_model.predict(x).flatten() if model_name == 'Neural Network' else current_model.predict(x)
        return predict_fn
        
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_scaled,
        feature_names=X.columns,
        class_names=['MEDV'],
        mode='regression'
    )
    exp = lime_explainer.explain_instance(X_test_scaled[0], make_predict_fn(model, name), num_features=10)
    exp.save_to_file(f'results/interpretability/{safe_name}_lime_explanation.html')
    try:
        lime_vals = exp.as_list()
        # Sort by absolute importance
        lime_vals_sorted = sorted(lime_vals, key=lambda x: abs(x[1]))
        features_labels = [v[0] for v in lime_vals_sorted]
        values = [v[1] for v in lime_vals_sorted]
        colors = ['#e74c3c' if v < 0 else '#2ecc71' for v in values]

        fig, ax = plt.subplots(figsize=(10, 7))
        bars = ax.barh(features_labels, values, color=colors, edgecolor='white', linewidth=0.5)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            x_pos = bar.get_width()
            ax.text(
                x_pos + (0.02 if val >= 0 else -0.02),
                bar.get_y() + bar.get_height() / 2,
                f'{val:+.3f}',
                va='center',
                ha='left' if val >= 0 else 'right',
                fontsize=9, fontweight='bold',
                color='white'
            )

        ax.axvline(0, color='white', linewidth=1.2, linestyle='--', alpha=0.6)
        ax.set_xlabel('LIME Contribution (Impact on Predicted Price)', fontsize=11)
        ax.set_title(f'LIME Local Explanation — {name}', fontsize=14, fontweight='bold', pad=15)
        ax.set_facecolor('#1a1a2e')
        fig.patch.set_facecolor('#1a1a2e')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.title.set_color('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#444')
        ax.spines['bottom'].set_color('#444')

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#2ecc71', label='Increases Price'),
            Patch(facecolor='#e74c3c', label='Decreases Price'),
        ]
        ax.legend(handles=legend_elements, loc='lower right',
                  facecolor='#2a2a4a', edgecolor='none', labelcolor='white', fontsize=9)

        plt.tight_layout()
        fig.savefig(
            f'results/interpretability/{safe_name}_lime_barplot.png',
            dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor()
        )
        plt.close(fig)
    except Exception as le:
        print(f"    LIME bar plot export failed for {name}: {le}")

    # 3. Residual Analysis
    preds = make_predict_fn(model, name)(X_test_scaled)
    residuals = y_test - preds

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].scatter(y_test, preds, alpha=0.5)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0].set_xlabel('Actual Price')
    axes[0].set_ylabel('Predicted Price')
    axes[0].set_title(f'Actual vs Predicted ({name})')

    axes[1].scatter(preds, residuals, alpha=0.5)
    axes[1].axhline(0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted Price')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title(f'Residuals vs Predicted ({name})')
    plt.tight_layout()
    plt.savefig(f'results/evaluation/{safe_name}_residual_analysis.png')
    plt.close()

    # 4. Learning Curve
    try:
        train_sizes, train_scores, val_scores = learning_curve(
            model, X_train_scaled, y_train, cv=3, scoring='neg_mean_squared_error',
            train_sizes=np.linspace(0.1, 1.0, 5), n_jobs=1
        )
        train_rmse = np.sqrt(-train_scores.mean(axis=1))
        val_rmse = np.sqrt(-val_scores.mean(axis=1))

        plt.figure(figsize=(8, 6))
        plt.plot(train_sizes, train_rmse, 'o-', color='r', label='Training RMSE')
        plt.plot(train_sizes, val_rmse, 'o-', color='g', label='Cross-validation RMSE')
        plt.title(f'Learning Curve ({name})')
        plt.xlabel('Training Set Size')
        plt.ylabel('RMSE')
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(f'results/evaluation/{safe_name}_learning_curve.png')
        plt.close()
    except Exception as e:
        print(f"    Failed to generate Learning Curve for {name}: {e}")

# 7. Save Models for Web Application
print("\nSaving final tuned models and scaler for Web Application...")
import joblib
os.makedirs('saved_models', exist_ok=True)

joblib.dump(scaler, 'saved_models/scaler.pkl')
joblib.dump(X_train_scaled, 'saved_models/background_data.pkl')

for name, model in tuned_models.items():
    safe_name = name.replace(' ', '_').lower()
    if name == 'Neural Network':
        # Safest way to save Keras models from scikeras
        model.model_.save(f'saved_models/{safe_name}.keras')
    else:
        joblib.dump(model, f'saved_models/{safe_name}.pkl')

# Metrics for FastAPI /metrics + dashboard (RMSE/MAE in $1000s as in sklearn targets)
metrics_for_ui = {}
for name, row in tuned_results_df.iterrows():
    metrics_for_ui[name] = {
        'r2':   float(row['Test_R2']),
        'rmse': float(row['Test_RMSE']),
        'mae':  float(row['Test_MAE']),
    }
with open('saved_models/metrics.json', 'w', encoding='utf-8') as mf:
    json.dump(metrics_for_ui, mf, indent=2)
print("[OK] saved_models/metrics.json written for web app.")

print("Pipeline execution complete! Check the 'results' and 'saved_models' directories for all outputs.")
