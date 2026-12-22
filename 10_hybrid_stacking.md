# 10. Hybrid Ensemble（非監督異常分數＋監督式融合）

## 簡介
- **類型**：混合式／堆疊集成（Unsupervised Anomaly Scores + Supervised Meta-Learner）
- **核心概念**：先以多種互補的非監督異常偵測器（如 `Isolation Forest` + `ECOD`）計算異常分數，再將這些分數作為額外特徵輸入監督模型（如 `LightGBM`）。
- **適用 `creditcard.csv` 的理由**：
  - 同時結合**已知詐欺型態的高精準辨識能力**（來自 LightGBM）與**對未知／新型態異常的敏感度**（來自 IF 與 ECOD）。
- **注意事項**：
  - **嚴防資料洩漏**：訓練集上的非監督異常分數應透過 **Out-of-Fold（折外預測）** 產生，避免監督模型過度依賴樣本內（in-sample）的分數表現。
  - 若進一步加入 Autoencoder 重建誤差作為第三組異常分數，多樣性會更高。

## 安裝套件
```bash
pip install pandas numpy scikit-learn lightgbm pyod
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
import lightgbm as lgb
from pyod.models.ecod import ECOD
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report

# 1. 讀取資料並去重
df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)
train_mask = df["Time"] < 86400
y = df["Class"].values

hour = (df["Time"] / 3600.0) % 24.0
X = df.drop(columns=["Class", "Time"]).copy()
X["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
X["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
X["Amount"] = np.log1p(X["Amount"])

X_train, y_train = X[train_mask].reset_index(drop=True), y[train_mask]
X_test, y_test = X[~train_mask].reset_index(drop=True), y[~train_mask]

# 2. 以 5-Fold Out-of-Fold 產生訓練集非監督異常分數（避免資料洩漏）
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_if = np.zeros(len(X_train))
oof_ecod = np.zeros(len(X_train))

for tr_idx, va_idx in skf.split(X_train, y_train):
    iso = IsolationForest(n_estimators=150, random_state=42, n_jobs=-1)
    iso.fit(X_train.iloc[tr_idx])
    oof_if[va_idx] = -iso.decision_function(X_train.iloc[va_idx])

    ecod = ECOD(n_jobs=-1)
    ecod.fit(X_train.iloc[tr_idx])
    oof_ecod[va_idx] = ecod.decision_function(X_train.iloc[va_idx])

# 3. 用完整訓練集重新擬合非監督模型，產生測試集異常分數
iso_full = IsolationForest(n_estimators=150, random_state=42, n_jobs=-1).fit(X_train)
ecod_full = ECOD(n_jobs=-1).fit(X_train)

X_train_aug = X_train.copy()
X_train_aug["if_score"] = oof_if
X_train_aug["ecod_score"] = oof_ecod

X_test_aug = X_test.copy()
X_test_aug["if_score"] = -iso_full.decision_function(X_test)
X_test_aug["ecod_score"] = ecod_full.decision_function(X_test)

# 4. 訓練融合後的監督模型（LightGBM）
spw = np.sqrt((y_train == 0).sum() / (y_train == 1).sum())
meta_model = lgb.LGBMClassifier(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=6,
    min_child_samples=50,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=spw,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
meta_model.fit(X_train_aug, y_train)

# 5. 評估
probs = meta_model.predict_proba(X_test_aug)[:, 1]
y_pred = (probs >= 0.5).astype(int)

print(f"PR-AUC  : {average_precision_score(y_test, probs):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, probs):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
