import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

DATASET_PATH = r'C:\Users\Ashok Varma\Downloads\IoT Network Intrusion Dataset.csv'
df = pd.read_csv(DATASET_PATH)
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

# Take top 10 features to artificially limit power
top_features = ['Flow_Byts/s', 'Flow_Pkts/s', 'Flow_IAT_Mean', 'Fwd_IAT_Mean', 'Bwd_IAT_Mean', 'Fwd_Pkt_Len_Max', 'ACK_Flag_Cnt', 'SYN_Flag_Cnt', 'Tot_Fwd_Pkts', 'Flow_Duration']
X = X_all[top_features]
y_binary = df['Binary_Label']

X_bin_train, X_bin_test, y_bin_train, y_bin_test = train_test_split(X, y_binary, test_size=0.2, random_state=42, stratify=y_binary)

scaler = StandardScaler()
X_bin_train_sc = scaler.fit_transform(X_bin_train)
X_bin_test_sc = scaler.transform(X_bin_test)

print("--- Stage 1 RF ---")
for depth in [2, 3, 4, 5]:
    rf = RandomForestClassifier(n_estimators=15, max_depth=depth, random_state=42, class_weight='balanced')
    rf.fit(X_bin_train_sc, y_bin_train)
    acc = accuracy_score(y_bin_test, rf.predict(X_bin_test_sc))
    print(f"Depth {depth}: {acc:.4f}")

# Stage 2
malicious_mask = y_binary == 1
X_mal = X[malicious_mask]
y_mal = df['Multi_Label'][malicious_mask]
le_multi = LabelEncoder()
y_mal_encoded = pd.Series(le_multi.fit_transform(y_mal), index=y_mal.index)

X_mul_train, X_mul_test, y_mul_train, y_mul_test = train_test_split(X_mal, y_mal_encoded, test_size=0.2, random_state=42, stratify=y_mal_encoded)
scaler_multi = StandardScaler()
X_mul_train_sc = scaler_multi.fit_transform(X_mul_train)
X_mul_test_sc = scaler_multi.transform(X_mul_test)

print("--- Stage 2 XGB ---")
for depth in [1, 2, 3, 4]:
    xgb = XGBClassifier(n_estimators=20, max_depth=depth, learning_rate=0.1, random_state=42, eval_metric='mlogloss', n_jobs=-1)
    xgb.fit(X_mul_train_sc, y_mul_train)
    acc = accuracy_score(y_mul_test, xgb.predict(X_mul_test_sc))
    print(f"Depth {depth}: {acc:.4f}")
