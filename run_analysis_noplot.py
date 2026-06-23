"""
🩺 Diabetes Prediction - ML Pipeline (no plots)
Author: Tohme Tohme | github.com/tto3me
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)

import warnings
warnings.filterwarnings('ignore')

print("=" * 58)
print("   🩺  DIABETES PREDICTION — ML PIPELINE")
print("   👤  Author : Tohme Tohme")
print("   🐙  GitHub : github.com/tto3me")
print("=" * 58)

# ── 1. LOAD DATA ──────────────────────────────────────────
print("\n📂  Step 1 — Loading dataset...")
df = pd.read_csv('diabetes.csv')
print(f"     Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"     Columns: {list(df.columns)}")
dist = df['Outcome'].value_counts()
print(f"     Target : No Diabetes={dist[0]}  |  Diabetes={dist[1]}")

# ── 2. DATA CLEANING ──────────────────────────────────────
print("\n🧹  Step 2 — Cleaning data (fixing impossible zeros)...")
zero_not_allowed = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df_clean = df.copy()
for col in zero_not_allowed:
    n_zeros = (df_clean[col] == 0).sum()
    df_clean[col] = df_clean[col].replace(0, np.nan)
    median_val = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(median_val)
    print(f"     {col:<25} {n_zeros} zeros → replaced with median {median_val:.1f}")

print(f"\n     Missing values after cleaning: {df_clean.isnull().sum().sum()} ✅")

# ── 3. EDA SUMMARY ────────────────────────────────────────
print("\n📊  Step 3 — EDA Summary (key stats by outcome)...")
eda = df_clean.groupby('Outcome')[['Glucose', 'BMI', 'Age', 'Insulin']].mean().round(2)
eda.index = ['No Diabetes', 'Diabetes']
print(eda.to_string())

corr_with_target = df_clean.corr()['Outcome'].drop('Outcome').sort_values(ascending=False)
print("\n     🔍 Feature correlation with Outcome (Diabetes):")
for feat, val in corr_with_target.items():
    bar = '█' * int(abs(val) * 20)
    sign = '+' if val > 0 else '-'
    print(f"     {feat:<30} {sign}{abs(val):.3f}  {bar}")

# ── 4. PREPARE DATA ───────────────────────────────────────
print("\n⚙️   Step 4 — Preparing features...")
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print(f"     Train set : {X_train.shape[0]} samples")
print(f"     Test set  : {X_test.shape[0]} samples")
print(f"     Scaling   : StandardScaler applied ✅")

# ── 5. TRAIN MODELS ───────────────────────────────────────
print("\n🤖  Step 5 — Training models...")

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
y_pred_lr  = lr.predict(X_test_scaled)
y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
acc_lr  = accuracy_score(y_test, y_pred_lr)
auc_lr  = roc_auc_score(y_test, y_proba_lr)
print(f"     ✅ Logistic Regression trained")

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf  = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]
acc_rf  = accuracy_score(y_test, y_pred_rf)
auc_rf  = roc_auc_score(y_test, y_proba_rf)
print(f"     ✅ Random Forest trained")

# ── 6. EVALUATION ─────────────────────────────────────────
print("\n📈  Step 6 — Evaluation")

print("\n     ── Logistic Regression ──")
print(classification_report(y_test, y_pred_lr,
      target_names=['No Diabetes', 'Diabetes'], digits=3))

print("     ── Random Forest ──")
print(classification_report(y_test, y_pred_rf,
      target_names=['No Diabetes', 'Diabetes'], digits=3))

print("     ── Confusion Matrix: Logistic Regression ──")
cm_lr = confusion_matrix(y_test, y_pred_lr)
print(f"     {'':15} Pred: No Diabetes   Pred: Diabetes")
print(f"     Actual: No Diab.   {cm_lr[0][0]:<20} {cm_lr[0][1]}")
print(f"     Actual: Diabetes   {cm_lr[1][0]:<20} {cm_lr[1][1]}")

print("\n     ── Confusion Matrix: Random Forest ──")
cm_rf = confusion_matrix(y_test, y_pred_rf)
print(f"     {'':15} Pred: No Diabetes   Pred: Diabetes")
print(f"     Actual: No Diab.   {cm_rf[0][0]:<20} {cm_rf[0][1]}")
print(f"     Actual: Diabetes   {cm_rf[1][0]:<20} {cm_rf[1][1]}")

# ── 7. FEATURE IMPORTANCE ────────────────────────────────
print("\n🏆  Step 7 — Feature Importance (Random Forest)")
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances_sorted = importances.sort_values(ascending=False)
for feat, imp in importances_sorted.items():
    bar = '█' * int(imp * 50)
    print(f"     {feat:<30} {imp:.4f}  {bar}")

# ── 8. FINAL RESULTS ──────────────────────────────────────
print("\n" + "=" * 58)
print("              📊  FINAL RESULTS")
print("=" * 58)
print(f"  {'Model':<25} {'Accuracy':>10}  {'ROC-AUC':>10}")
print(f"  {'-'*45}")
print(f"  {'Logistic Regression':<25} {acc_lr*100:>9.1f}%  {auc_lr:>10.4f}")
print(f"  {'Random Forest':<25} {acc_rf*100:>9.1f}%  {auc_rf:>10.4f}")
print("=" * 58)

best_name = "Random Forest" if auc_rf >= auc_lr else "Logistic Regression"
best_acc  = acc_rf if auc_rf >= auc_lr else acc_lr
best_auc  = auc_rf if auc_rf >= auc_lr else auc_lr
print(f"\n  🥇  Best model : {best_name}")
print(f"      Accuracy   : {best_acc*100:.1f}%")
print(f"      ROC-AUC    : {best_auc:.4f}")
print(f"\n  🔑  Top predictor: {importances_sorted.index[0]}")
print("=" * 58)
print("  ✅  Pipeline complete! — Tohme Tohme | github.com/tto3me")
print("=" * 58)
