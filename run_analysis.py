"""
🩺 Diabetes Prediction - Full ML Pipeline
Author: Tohme Tohme
GitHub: https://github.com/tto3me
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (saves plots to files)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)

import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.figsize'] = (10, 6)

os.makedirs('plots', exist_ok=True)

print("=" * 55)
print("   🩺 DIABETES PREDICTION — ML PIPELINE")
print("   Author: Tohme Tohme | github.com/tto3me")
print("=" * 55)

# ── 1. LOAD DATA ──────────────────────────────────────────
print("\n📂 Loading dataset...")
df = pd.read_csv('diabetes.csv')
print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Target distribution: {df['Outcome'].value_counts().to_dict()}")

# ── 2. DATA CLEANING ──────────────────────────────────────
print("\n🧹 Cleaning data...")
zero_not_allowed = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df_clean = df.copy()
for col in zero_not_allowed:
    n_zeros = (df_clean[col] == 0).sum()
    df_clean[col] = df_clean[col].replace(0, np.nan)
    median_val = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(median_val)
    print(f"   {col}: replaced {n_zeros} zeros with median={median_val:.1f}")

# ── 3. EDA PLOTS ──────────────────────────────────────────
print("\n📊 Generating EDA plots...")

# 3a. Class distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
counts = df_clean['Outcome'].value_counts()
labels = ['No Diabetes (0)', 'Diabetes (1)']
colors = ['#4C9BE8', '#E85C5C']
axes[0].pie(counts, labels=labels, colors=colors, autopct='%1.1f%%',
            startangle=90, explode=(0, 0.05), shadow=True)
axes[0].set_title('Class Distribution', fontsize=14, fontweight='bold')
sns.countplot(x='Outcome', data=df_clean, palette=['#4C9BE8', '#E85C5C'], ax=axes[1])
axes[1].set_title('Count by Outcome', fontsize=14, fontweight='bold')
axes[1].set_xticklabels(['No Diabetes', 'Diabetes'])
for p in axes[1].patches:
    axes[1].annotate(str(int(p.get_height())),
                     (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontweight='bold', fontsize=12)
plt.suptitle('Target Variable Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/01_class_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ plots/01_class_distribution.png")

# 3b. Feature distributions
features = ['Glucose', 'BMI', 'Age', 'BloodPressure', 'Insulin', 'DiabetesPedigreeFunction']
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, feat in enumerate(features):
    df_clean[df_clean['Outcome'] == 0][feat].hist(ax=axes[i], alpha=0.6, color='#4C9BE8', label='No Diabetes', bins=25)
    df_clean[df_clean['Outcome'] == 1][feat].hist(ax=axes[i], alpha=0.6, color='#E85C5C', label='Diabetes', bins=25)
    axes[i].set_title(feat, fontsize=13, fontweight='bold')
    axes[i].legend()
plt.suptitle('Feature Distributions by Diabetes Outcome', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/02_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ plots/02_feature_distributions.png")

# 3c. Correlation heatmap
plt.figure(figsize=(10, 8))
corr = df_clean.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, vmin=-1, vmax=1, linewidths=0.5, annot_kws={'size': 10})
plt.title('Correlation Matrix', fontsize=16, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('plots/03_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ plots/03_correlation_heatmap.png")

# 3d. Boxplots
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, feat in zip(axes, ['Glucose', 'BMI', 'Age']):
    sns.boxplot(x='Outcome', y=feat, data=df_clean, palette=['#4C9BE8', '#E85C5C'], ax=ax)
    ax.set_xticklabels(['No Diabetes', 'Diabetes'])
    ax.set_title(f'{feat} vs Outcome', fontsize=13, fontweight='bold')
plt.suptitle('Key Features by Diabetes Status', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/04_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ plots/04_boxplots.png")

# ── 4. PREPARE DATA ───────────────────────────────────────
print("\n⚙️  Preparing features...")
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print(f"   Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

# ── 5. TRAIN MODELS ───────────────────────────────────────
print("\n🤖 Training models...")

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
y_pred_lr  = lr.predict(X_test_scaled)
y_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
print(f"   Logistic Regression → Accuracy: {accuracy_score(y_test, y_pred_lr):.4f} | AUC: {roc_auc_score(y_test, y_proba_lr):.4f}")

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf  = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]
print(f"   Random Forest       → Accuracy: {accuracy_score(y_test, y_pred_rf):.4f} | AUC: {roc_auc_score(y_test, y_proba_rf):.4f}")

# ── 6. EVALUATION PLOTS ───────────────────────────────────
print("\n📈 Generating evaluation plots...")

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, y_pred, title in zip(axes, [y_pred_lr, y_pred_rf], ['Logistic Regression', 'Random Forest']):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'],
                linewidths=1, linecolor='white')
    ax.set_title(f'Confusion Matrix\n{title}', fontsize=13, fontweight='bold')
    ax.set_ylabel('Actual', fontweight='bold')
    ax.set_xlabel('Predicted', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/05_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ plots/05_confusion_matrices.png")

# ROC curves
plt.figure(figsize=(9, 7))
for y_proba, label, color in [(y_proba_lr, 'Logistic Regression', '#4C9BE8'), (y_proba_rf, 'Random Forest', '#E85C5C')]:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{label} (AUC = {auc:.3f})', lw=2.5, color=color)
plt.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.6, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve Comparison', fontsize=15, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig('plots/06_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ plots/06_roc_curves.png")

# Feature importance
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances_sorted = importances.sort_values(ascending=True)
plt.figure(figsize=(9, 6))
colors_bar = ['#E85C5C' if imp > 0.15 else '#4C9BE8' for imp in importances_sorted]
importances_sorted.plot(kind='barh', color=colors_bar, edgecolor='white')
plt.title('Feature Importance — Random Forest', fontsize=15, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)
plt.axvline(x=0.15, color='red', linestyle='--', alpha=0.5, label='Threshold 15%')
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig('plots/07_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ plots/07_feature_importance.png")

# ── 7. FINAL RESULTS ──────────────────────────────────────
print("\n" + "=" * 55)
print("        📊 FINAL RESULTS SUMMARY")
print("=" * 55)
results = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest'],
    'Accuracy': [
        round(accuracy_score(y_test, y_pred_lr), 4),
        round(accuracy_score(y_test, y_pred_rf), 4)
    ],
    'ROC-AUC': [
        round(roc_auc_score(y_test, y_proba_lr), 4),
        round(roc_auc_score(y_test, y_proba_rf), 4)
    ]
}).sort_values('ROC-AUC', ascending=False).reset_index(drop=True)

print(results.to_string(index=False))
best = results.iloc[0]
print(f"\n🥇 Best model: {best['Model']}")
print(f"   Accuracy : {best['Accuracy']*100:.1f}%")
print(f"   ROC-AUC  : {best['ROC-AUC']:.4f}")
print("\n✅ Top 3 most important features:")
print(importances.sort_values(ascending=False).head(3).to_string())
print("\n" + "=" * 55)
print("✅ All 7 plots saved to ./plots/")
print("✅ Pipeline complete!")
print("=" * 55)
