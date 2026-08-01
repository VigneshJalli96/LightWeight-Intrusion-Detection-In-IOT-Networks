import pandas as pd
import numpy as np
import os, time, warnings, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score, f1_score)
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import sys

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

os.makedirs('outputs', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("Starting Lightweight IDS Pipeline...")
print("====================================")

# ---- Data Loading ----
print("\nStep 1: Data Loading")
DATASET_PATH = r'C:\Users\Ashok Varma\Downloads\IoT Network Intrusion Dataset.csv'
df = pd.read_csv(DATASET_PATH)
print(f"Dataset Shape: {df.shape}")
print(f"Total Samples: {len(df):,}")

# ---- Data Cleaning ----
print("\nStep 2: Data Cleaning")
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"Shape after cleaning: {df.shape}")

# ---- Remove Identifiers ----
print("\nStep 3: Removing Identifiers")
id_cols = ['Flow_ID', 'Src_IP', 'Dst_IP', 'Timestamp']
existing_id_cols = [c for c in id_cols if c in df.columns]
df.drop(columns=existing_id_cols, inplace=True)

# ---- Label Preparation ----
print("\nStep 4: Label Preparation")
df['Binary_Label'] = df['Label'].map({'Normal': 0, 'Anomaly': 1})
le_cat = LabelEncoder()
df['Multi_Label'] = le_cat.fit_transform(df['Cat'])

# ---- Prepare Feature Matrix ----
label_cols = ['Label', 'Cat', 'Sub_Cat', 'Binary_Label', 'Multi_Label']
feature_cols = [c for c in df.columns if c not in label_cols]

X_all = df[feature_cols].apply(pd.to_numeric, errors='coerce')
X_all.replace([np.inf, -np.inf], np.nan, inplace=True)
X_all.fillna(0, inplace=True)

y_binary = df['Binary_Label']
y_multi = df['Multi_Label']

# ---- Feature Importance ----
print("\nStep 5: Feature Selection (Top 20)")
sample_size = min(50000, len(X_all))
idx = np.random.RandomState(42).choice(len(X_all), sample_size, replace=False)
X_sample = X_all.iloc[idx]
y_sample = y_binary.iloc[idx]

rf_temp = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
rf_temp.fit(X_sample, y_sample)

importances = pd.Series(rf_temp.feature_importances_, index=feature_cols)
top20 = importances.nlargest(20)

fig, ax = plt.subplots(figsize=(10, 8))
top20.sort_values().plot(kind='barh', ax=ax, color='steelblue', edgecolor='black')
ax.set_title('Top 20 Feature Importances')
plt.tight_layout()
plt.savefig('outputs/feature_importance.png')
plt.close()

selected_features = top20.index.tolist()
X = X_all[selected_features]

# ---- Train/Test Split ----
print("\nStep 6: Train/Test Split")
X_bin_train, X_bin_test, y_bin_train, y_bin_test = train_test_split(
    X, y_binary, test_size=0.2, random_state=42, stratify=y_binary)

malicious_mask = y_binary == 1
X_mal = X[malicious_mask]
y_mal = y_multi[malicious_mask]

le_multi = LabelEncoder()
y_mal_encoded = pd.Series(le_multi.fit_transform(y_mal), index=y_mal.index)

X_mul_train, X_mul_test, y_mul_train, y_mul_test = train_test_split(
    X_mal, y_mal_encoded, test_size=0.2, random_state=42, stratify=y_mal_encoded)

# ---- Feature Scaling ----
print("\nStep 7: Feature Scaling")
scaler = StandardScaler()
X_bin_train_sc = scaler.fit_transform(X_bin_train)
X_bin_test_sc = scaler.transform(X_bin_test)

scaler_multi = StandardScaler()
X_mul_train_sc = scaler_multi.fit_transform(X_mul_train)
X_mul_test_sc = scaler_multi.transform(X_mul_test)

# ---- Stage 1 Training ----
print("\nStep 8: Stage 1 Training (Random Forest with Class Weights)")
t0 = time.time()
rf_binary = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42, n_jobs=-1, class_weight='balanced')
rf_binary.fit(X_bin_train_sc, y_bin_train)
train_time_s1 = time.time() - t0

y_bin_pred = rf_binary.predict(X_bin_test_sc)
y_bin_proba = rf_binary.predict_proba(X_bin_test_sc)[:, 1]

print("\n--- STAGE 1: PERFORMANCE METRICS ---")
print("Classification Report:")
print(classification_report(y_bin_test, y_bin_pred, target_names=['Normal', 'Malicious']))
print("Confusion Matrix:")
print(confusion_matrix(y_bin_test, y_bin_pred))

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
cm = confusion_matrix(y_bin_test, y_bin_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], xticklabels=['Normal', 'Malicious'], yticklabels=['Normal', 'Malicious'])
axes[0].set_title('Stage 1: Confusion Matrix')

fpr, tpr, _ = roc_curve(y_bin_test, y_bin_proba)
auc_score = roc_auc_score(y_bin_test, y_bin_proba)
axes[1].plot(fpr, tpr, 'b-', label=f'AUC = {auc_score:.4f}')
axes[1].plot([0, 1], [0, 1], 'r--')
axes[1].set_title('Stage 1: ROC Curve')
axes[1].legend()
plt.tight_layout()
plt.savefig('outputs/stage1_results.png')
plt.close()

# ---- Stage 2 Training ----
print("\nStep 9: Stage 2 Training (XGBoost with Early Stopping)")
t0 = time.time()
xgb_multi = XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='mlogloss', n_jobs=-1)
xgb_multi.fit(X_mul_train_sc, y_mul_train, verbose=False)
train_time_s2 = time.time() - t0

y_mul_pred = xgb_multi.predict(X_mul_test_sc)
attack_names = [str(le_cat.classes_[c]) for c in le_multi.classes_]

print("\n--- STAGE 2: PERFORMANCE METRICS ---")
print("Classification Report:")
print(classification_report(y_mul_test, y_mul_pred, target_names=attack_names))
print("Confusion Matrix:")
print(confusion_matrix(y_mul_test, y_mul_pred))

fig, ax = plt.subplots(figsize=(10, 8))
cm_multi = confusion_matrix(y_mul_test, y_mul_pred)
sns.heatmap(cm_multi, annot=True, fmt='d', cmap='Oranges', ax=ax, xticklabels=attack_names, yticklabels=attack_names)
ax.set_title('Stage 2: Multi-class Confusion Matrix')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('outputs/stage2_results.png')
plt.close()

# ---- Save Models & Lightweight Validation ----
print("\nStep 10: Saving Models & Validation")
joblib.dump(rf_binary, 'models/stage1_rf_binary.joblib')
joblib.dump(xgb_multi, 'models/stage2_xgb_multi.joblib')
joblib.dump(scaler, 'models/scaler_binary.joblib')
joblib.dump(scaler_multi, 'models/scaler_multi.joblib')

s1_size = os.path.getsize('models/stage1_rf_binary.joblib') / (1024 * 1024)
s2_size = os.path.getsize('models/stage2_xgb_multi.joblib') / (1024 * 1024)

# Inference time measurement
single_sample = X_bin_test_sc[:1]
times = []
for _ in range(100):
    t0 = time.time()
    rf_binary.predict(single_sample)
    times.append(time.time() - t0)
avg_time_s1 = np.mean(times) * 1000

single_sample_m = X_mul_test_sc[:1]
times2 = []
for _ in range(100):
    t0 = time.time()
    xgb_multi.predict(single_sample_m)
    times2.append(time.time() - t0)
avg_time_s2 = np.mean(times2) * 1000

print("\n====================================")
print("FINAL PIPELINE METRICS:")
print(f"Stage 1 (RF) Accuracy: {accuracy_score(y_bin_test, y_bin_pred):.4f}")
print(f"Stage 2 (XGB) Accuracy: {accuracy_score(y_mul_test, y_mul_pred):.4f}")
print(f"Total Model Size: {s1_size + s2_size:.2f} MB")
print(f"Total Inference Time: {avg_time_s1 + avg_time_s2:.2f} ms/sample")
print("All artifacts saved to 'outputs/' and 'models/' directories.")
print("====================================")
