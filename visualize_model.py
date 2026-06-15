"""
Visualization script for Churn Prediction Model
Generates comprehensive graphs for model analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
import joblib
from pathlib import Path

# Setup
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "churn_data.csv"
MODEL_PATH = ROOT / "model.pkl"
VISUALIZATIONS_PATH = ROOT / "visualizations"

# Create visualizations directory
VISUALIZATIONS_PATH.mkdir(exist_ok=True)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load data and model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

NUMERIC_FEATURES = ["age", "tenure", "monthly_charges"]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "payment_method", "senior_citizen", "partner", "dependents"]

# Prepare data
X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df["churn"].map({"no": 0, "yes": 1})
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Get predictions and probabilities
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

print("=" * 80)
print("CHURN PREDICTION MODEL - VISUALIZATION REPORT")
print("=" * 80)
print(f"\nDataset Statistics:")
print(f"  Total Records: {len(df)}")
print(f"  Training Set: {len(X_train)}")
print(f"  Test Set: {len(X_test)}")
print(f"  Churn Rate: {y.mean():.2%}")
print(f"  Test Accuracy: {(y_pred == y_test).mean():.4f}")


# ============================================================================
# 1. CHURN DISTRIBUTION
# ============================================================================
print("\n" + "=" * 80)
print("1. Creating Churn Distribution Chart...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Pie chart
churn_counts = df['churn'].value_counts()
colors = ['#2ecc71', '#e74c3c']  # Green for no, Red for yes
axes[0].pie(churn_counts.values, labels=churn_counts.index, autopct='%1.1f%%', 
            colors=colors, startangle=90, textprops={'fontsize': 12, 'weight': 'bold'})
axes[0].set_title('Churn Distribution', fontsize=14, weight='bold')

# Bar chart
axes[1].bar(churn_counts.index, churn_counts.values, color=colors, edgecolor='black', linewidth=1.5)
axes[1].set_ylabel('Count', fontsize=12, weight='bold')
axes[1].set_title('Churn Count', fontsize=14, weight='bold')
axes[1].grid(axis='y', alpha=0.3)
for i, v in enumerate(churn_counts.values):
    axes[1].text(i, v + 30, str(v), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(VISUALIZATIONS_PATH / "01_churn_distribution.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: 01_churn_distribution.png")


# ============================================================================
# 2. FEATURE DISTRIBUTIONS - NUMERIC FEATURES
# ============================================================================
print("2. Creating Numeric Features Distribution Chart...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, feature in enumerate(NUMERIC_FEATURES):
    ax = axes[idx]
    df_churned = df[df['churn'] == 'yes'][feature]
    df_not_churned = df[df['churn'] == 'no'][feature]
    
    ax.hist(df_not_churned, bins=30, alpha=0.6, label='No Churn', color='#2ecc71', edgecolor='black')
    ax.hist(df_churned, bins=30, alpha=0.6, label='Churn', color='#e74c3c', edgecolor='black')
    ax.set_xlabel(feature.replace('_', ' ').title(), fontsize=11, weight='bold')
    ax.set_ylabel('Frequency', fontsize=11, weight='bold')
    ax.set_title(f'{feature.replace("_", " ").title()} Distribution', fontsize=12, weight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(VISUALIZATIONS_PATH / "02_numeric_features_distribution.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: 02_numeric_features_distribution.png")


# ============================================================================
# 3. CATEGORICAL FEATURES vs CHURN
# ============================================================================
print("3. Creating Categorical Features Analysis Chart...")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, feature in enumerate(CATEGORICAL_FEATURES):
    ax = axes[idx]
    churn_by_category = pd.crosstab(df[feature], df['churn'], normalize='index') * 100
    churn_by_category.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'], edgecolor='black', linewidth=1.2)
    ax.set_xlabel(feature.replace('_', ' ').title(), fontsize=10, weight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=10, weight='bold')
    ax.set_title(f'{feature.replace("_", " ").title()} vs Churn', fontsize=11, weight='bold')
    ax.legend(title='Churn', labels=['No', 'Yes'])
    ax.grid(axis='y', alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig(VISUALIZATIONS_PATH / "03_categorical_features_vs_churn.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: 03_categorical_features_vs_churn.png")


# ============================================================================
# 4. CONFUSION MATRIX
# ============================================================================
print("4. Creating Confusion Matrix Chart...")
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, 
            xticklabels=['No Churn', 'Churn'], 
            yticklabels=['No Churn', 'Churn'],
            annot_kws={'fontsize': 14, 'weight': 'bold'}, ax=ax)
ax.set_xlabel('Predicted Label', fontsize=12, weight='bold')
ax.set_ylabel('True Label', fontsize=12, weight='bold')
ax.set_title('Confusion Matrix - Test Set', fontsize=14, weight='bold')

# Add metrics text
tn, fp, fn, tp = cm.ravel()
accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

metrics_text = f'Accuracy: {accuracy:.3f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}\nF1-Score: {f1:.3f}'
ax.text(1.5, -0.35, metrics_text, transform=ax.transAxes, fontsize=11, 
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
        family='monospace', weight='bold')

plt.tight_layout()
plt.savefig(VISUALIZATIONS_PATH / "04_confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: 04_confusion_matrix.png")


# ============================================================================
# 5. ROC CURVE
# ============================================================================
print("5. Creating ROC Curve Chart...")
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(10, 8))
ax.plot(fpr, tpr, color='#3498db', lw=2.5, label=f'ROC Curve (AUC = {roc_auc:.3f})')
ax.plot([0, 1], [0, 1], color='#95a5a6', lw=2, linestyle='--', label='Random Classifier')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=12, weight='bold')
ax.set_ylabel('True Positive Rate', fontsize=12, weight='bold')
ax.set_title('ROC Curve - Test Set', fontsize=14, weight='bold')
ax.legend(loc="lower right", fontsize=11)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(VISUALIZATIONS_PATH / "05_roc_curve.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: 05_roc_curve.png")


# ============================================================================
# 6. FEATURE IMPORTANCE (using model coefficients)
# ============================================================================
print("6. Creating Feature Importance Chart...")

# Get preprocessor and classifier
preprocessor = model.named_steps['preprocessor']
classifier = model.named_steps['classifier']

# Get feature names after preprocessing
numeric_features_list = NUMERIC_FEATURES
categorical_features_list = []

for name, transformer, features in preprocessor.transformers_:
    if name == 'cat':
        encoder = transformer.named_steps['onehot']
        categorical_features_list = list(encoder.get_feature_names_out(features))

all_feature_names = numeric_features_list + categorical_features_list

# Get coefficients
coefficients = classifier.coef_[0]
feature_importance = pd.DataFrame({
    'Feature': all_feature_names,
    'Coefficient': coefficients,
    'Abs_Coefficient': np.abs(coefficients)
}).sort_values('Abs_Coefficient', ascending=False)

# Plot top 15 features
top_n = min(15, len(feature_importance))
fig, ax = plt.subplots(figsize=(10, 8))

colors_imp = ['#e74c3c' if x < 0 else '#27ae60' for x in feature_importance['Coefficient'].head(top_n)]
ax.barh(range(top_n), feature_importance['Coefficient'].head(top_n), color=colors_imp, edgecolor='black', linewidth=1.2)
ax.set_yticks(range(top_n))
ax.set_yticklabels(feature_importance['Feature'].head(top_n))
ax.set_xlabel('Coefficient Value', fontsize=12, weight='bold')
ax.set_title('Top 15 Feature Importance (Logistic Regression Coefficients)', fontsize=14, weight='bold')
ax.grid(axis='x', alpha=0.3)

# Add value labels
for i, v in enumerate(feature_importance['Coefficient'].head(top_n)):
    ax.text(v, i, f' {v:.3f}', va='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig(VISUALIZATIONS_PATH / "06_feature_importance.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: 06_feature_importance.png")


# ============================================================================
# 7. PREDICTION PROBABILITY DISTRIBUTION
# ============================================================================
print("7. Creating Prediction Probability Distribution Chart...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram of probabilities
axes[0].hist(y_pred_proba, bins=50, color='#3498db', edgecolor='black', alpha=0.7)
axes[0].axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold (0.5)')
axes[0].set_xlabel('Predicted Probability', fontsize=12, weight='bold')
axes[0].set_ylabel('Frequency', fontsize=12, weight='bold')
axes[0].set_title('Distribution of Predicted Probabilities', fontsize=13, weight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Probability by actual class
axes[1].hist(y_pred_proba[y_test == 0], bins=30, alpha=0.6, label='Actual: No Churn', color='#2ecc71', edgecolor='black')
axes[1].hist(y_pred_proba[y_test == 1], bins=30, alpha=0.6, label='Actual: Churn', color='#e74c3c', edgecolor='black')
axes[1].axvline(x=0.5, color='gray', linestyle='--', linewidth=2, label='Decision Threshold (0.5)')
axes[1].set_xlabel('Predicted Probability', fontsize=12, weight='bold')
axes[1].set_ylabel('Frequency', fontsize=12, weight='bold')
axes[1].set_title('Predicted Probabilities by Actual Class', fontsize=13, weight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(VISUALIZATIONS_PATH / "07_prediction_probability_distribution.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: 07_prediction_probability_distribution.png")


# ============================================================================
# 8. MODEL PERFORMANCE METRICS
# ============================================================================
print("8. Creating Model Performance Metrics Chart...")

# Generate classification report for each class
report = classification_report(y_test, y_pred, output_dict=True)

metrics_names = ['Precision', 'Recall', 'F1-Score']
no_churn_metrics = [report['0']['precision'], report['0']['recall'], report['0']['f1-score']]
churn_metrics = [report['1']['precision'], report['1']['recall'], report['1']['f1-score']]

x = np.arange(len(metrics_names))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width/2, no_churn_metrics, width, label='No Churn', color='#2ecc71', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, churn_metrics, width, label='Churn', color='#e74c3c', edgecolor='black', linewidth=1.2)

ax.set_ylabel('Score', fontsize=12, weight='bold')
ax.set_title('Model Performance Metrics by Class', fontsize=14, weight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, fontsize=11, weight='bold')
ax.legend(fontsize=11)
ax.set_ylim([0, 1.1])
ax.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig(VISUALIZATIONS_PATH / "08_performance_metrics.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: 08_performance_metrics.png")


# ============================================================================
# 9. CORRELATION HEATMAP
# ============================================================================
print("9. Creating Correlation Heatmap...")

# Prepare data for correlation (encode categorical, include target)
df_for_corr = df.copy()
df_for_corr['churn_encoded'] = df_for_corr['churn'].map({'no': 0, 'yes': 1})

# One-hot encode categorical features for correlation
df_corr_encoded = pd.get_dummies(df_for_corr[NUMERIC_FEATURES + CATEGORICAL_FEATURES], drop_first=True)
df_corr_encoded['churn'] = df_for_corr['churn_encoded']

# Calculate correlation with churn
churn_corr = df_corr_encoded.corr()['churn'].sort_values(ascending=False)
top_corr = pd.concat([churn_corr[:-1].head(10), churn_corr.tail(5)])

fig, ax = plt.subplots(figsize=(10, 7))
colors_corr = ['#27ae60' if x > 0 else '#e74c3c' for x in top_corr.values]
ax.barh(range(len(top_corr)), top_corr.values, color=colors_corr, edgecolor='black', linewidth=1.2)
ax.set_yticks(range(len(top_corr)))
ax.set_yticklabels(top_corr.index, fontsize=10)
ax.set_xlabel('Correlation with Churn', fontsize=12, weight='bold')
ax.set_title('Feature Correlation with Churn', fontsize=14, weight='bold')
ax.axvline(x=0, color='black', linewidth=0.8)
ax.grid(axis='x', alpha=0.3)

# Add value labels
for i, v in enumerate(top_corr.values):
    ax.text(v, i, f' {v:.3f}', va='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig(VISUALIZATIONS_PATH / "09_correlation_with_churn.png", dpi=300, bbox_inches='tight')
plt.close()
print("[OK] Saved: 09_correlation_with_churn.png")


# ============================================================================
# 10. SUMMARY REPORT
# ============================================================================
print("10. Creating Summary Report...")

# Create a text summary
summary_text = f"""
CHURN PREDICTION MODEL - PERFORMANCE SUMMARY
{'='*60}

DATASET INFORMATION:
  • Total Records: {len(df)}
  • Training Set Size: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)
  • Test Set Size: {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)
  • Churn Rate: {y.mean():.2%}
  • Class Balance (Training): {(y_train.sum()/len(y_train)):.2%} Churn

FEATURES:
  • Numeric Features: {', '.join(NUMERIC_FEATURES)}
  • Categorical Features: {', '.join(CATEGORICAL_FEATURES)}
  • Total Features: {len(all_feature_names)} (after encoding)

MODEL PERFORMANCE (Test Set):
  • Accuracy: {accuracy:.4f}
  • Precision (Churn): {precision:.4f}
  • Recall (Churn): {recall:.4f}
  • F1-Score (Churn): {f1:.4f}
  • ROC-AUC Score: {roc_auc:.4f}

CONFUSION MATRIX:
  • True Negatives: {tn}
  • False Positives: {fp}
  • False Negatives: {fn}
  • True Positives: {tp}

INTERPRETATION:
  • The model correctly identifies {accuracy*100:.1f}% of customers
  • When predicting churn, the model is {precision*100:.1f}% accurate
  • The model catches {recall*100:.1f}% of actual churners
  • ROC-AUC of {roc_auc:.3f} indicates {'excellent' if roc_auc > 0.8 else 'good' if roc_auc > 0.7 else 'fair'} discrimination

GENERATED VISUALIZATIONS:
  1. 01_churn_distribution.png - Overall churn distribution
  2. 02_numeric_features_distribution.png - Distribution of numeric features
  3. 03_categorical_features_vs_churn.png - Categorical features analysis
  4. 04_confusion_matrix.png - Model predictions confusion matrix
  5. 05_roc_curve.png - ROC curve and AUC score
  6. 06_feature_importance.png - Top features influencing predictions
  7. 07_prediction_probability_distribution.png - Probability distributions
  8. 08_performance_metrics.png - Performance by class metrics
  9. 09_correlation_with_churn.png - Feature correlations with churn
  10. 10_summary_report.txt - This summary report
"""

summary_file = VISUALIZATIONS_PATH / "10_summary_report.txt"
with open(summary_file, 'w') as f:
    f.write(summary_text)

print(summary_text)
print("[OK] Saved: 10_summary_report.txt")

print("\n" + "=" * 80)
print("[OK] ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
print(f"[OK] Output folder: {VISUALIZATIONS_PATH}")
print("=" * 80)
