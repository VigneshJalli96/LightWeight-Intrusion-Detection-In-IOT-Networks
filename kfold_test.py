import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier
import warnings, time
warnings.filterwarnings('ignore')

print("Loading dataset...")
DATASET_PATH = r'C:\Users\Ashok Varma\Downloads\IoT Network Intrusion Dataset.csv'
df = pd.read_csv(DATASET_PATH)

# Cleaning
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

id_cols = ['Flow_ID', 'Src_IP', 'Dst_IP', 'Timestamp']
df.drop(columns=[c for c in id_cols if c in df.columns], inplace=True)

df['Binary_Label'] = df['Label'].map({'Normal': 0, 'Anomaly': 1})
le_cat = LabelEncoder()
df['Multi_Label'] = le_cat.fit_transform(df['Cat'])

feature_cols = [c for c in df.columns if c not in ['Label', 'Cat', 'Sub_Cat', 'Binary_Label', 'Multi_Label']]
X_all = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
X_all.replace([np.inf, -np.inf], 0, inplace=True)

y_binary = df['Binary_Label']
y_multi = df['Multi_Label']

# Feature selection (same as pipeline - top 20)
print("Feature selection...")
sample_size = min(50000, len(X_all))
idx = np.random.RandomState(42).choice(len(X_all), sample_size, replace=False)
rf_temp = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
rf_temp.fit(X_all.iloc[idx], y_binary.iloc[idx])
top20 = pd.Series(rf_temp.feature_importances_, index=feature_cols).nlargest(20).index.tolist()
X = X_all[top20]

# ===== STAGE 1: 5-Fold CV on Binary Classification =====
print("\n" + "="*50)
print("STAGE 1: 5-Fold CV (Random Forest - Binary)")
print("="*50)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

s1_accuracies = []
s1_f1_scores = []

t0 = time.time()
for fold, (train_idx, test_idx) in enumerate(skf.split(X, y_binary), 1):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y_binary.iloc[train_idx], y_binary.iloc[test_idx]
    
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    rf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42, n_jobs=-1, class_weight='balanced')
    rf.fit(X_train_sc, y_train)
    y_pred = rf.predict(X_test_sc)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    s1_accuracies.append(acc)
    s1_f1_scores.append(f1)
    print(f"  Fold {fold}: Accuracy = {acc:.4f}, F1 = {f1:.4f}")

s1_time = time.time() - t0
print(f"\n  Mean Accuracy: {np.mean(s1_accuracies):.4f} +/- {np.std(s1_accuracies):.4f}")
print(f"  Mean F1 Score: {np.mean(s1_f1_scores):.4f} +/- {np.std(s1_f1_scores):.4f}")
print(f"  Total time: {s1_time:.1f}s")

# ===== STAGE 2: 5-Fold CV on Multi-class (malicious only) =====
print("\n" + "="*50)
print("STAGE 2: 5-Fold CV (XGBoost - Multi-class)")
print("="*50)

malicious_mask = y_binary == 1
X_mal = X[malicious_mask]
y_mal = y_multi[malicious_mask]
le_multi = LabelEncoder()
y_mal_encoded = pd.Series(le_multi.fit_transform(y_mal), index=y_mal.index)

skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

s2_accuracies = []
s2_f1_scores = []

t0 = time.time()
for fold, (train_idx, test_idx) in enumerate(skf2.split(X_mal, y_mal_encoded), 1):
    X_train, X_test = X_mal.iloc[train_idx], X_mal.iloc[test_idx]
    y_train, y_test = y_mal_encoded.iloc[train_idx], y_mal_encoded.iloc[test_idx]
    
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    xgb = XGBClassifier(n_estimators=30, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='mlogloss', n_jobs=-1)
    xgb.fit(X_train_sc, y_train, verbose=False)
    y_pred = xgb.predict(X_test_sc)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    s2_accuracies.append(acc)
    s2_f1_scores.append(f1)
    print(f"  Fold {fold}: Accuracy = {acc:.4f}, F1 = {f1:.4f}")

s2_time = time.time() - t0
print(f"\n  Mean Accuracy: {np.mean(s2_accuracies):.4f} +/- {np.std(s2_accuracies):.4f}")
print(f"  Mean F1 Score: {np.mean(s2_f1_scores):.4f} +/- {np.std(s2_f1_scores):.4f}")
print(f"  Total time: {s2_time:.1f}s")

print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"Stage 1 (RF Binary):     {np.mean(s1_accuracies):.4f} +/- {np.std(s1_accuracies):.4f}")
print(f"Stage 2 (XGB Multi):     {np.mean(s2_accuracies):.4f} +/- {np.std(s2_accuracies):.4f}")
print("Done!")
