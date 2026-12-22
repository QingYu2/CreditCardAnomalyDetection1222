# 08. Random Forest（隨機森林）

## 簡介
- **類型**：監督式樹型集成（Bagging）
- **核心概念**：以 Bootstrap 抽樣與隨機特徵子集平行訓練多棵決策樹並平均投票，能捕捉非線性交互關係且低變異、不易過擬合。
- **適用 `creditcard.csv` 的理由**：
  - 樹模型對 `V5`/`V7`/`V28` 極端厚尾與 `Amount` 偏態**完全不敏感**，無需縮放特徵。
  - 可自動學出特定金額區間（如 `$0`、`$1.00`、`$99.99`）與凌晨時段的條件組合。
- **注意事項**：
  - 在 `577.88:1` 不平衡下建議使用 `class_weight="balanced_subsample"`（或改用 `imblearn.ensemble.BalancedRandomForestClassifier`）。
  - 訓練速度較 GBDT 慢，且預設閾值 `0.5` 可能偏保守，建議依 PR 曲線調整閾值。

## 安裝套件
```bash
pip install pandas numpy scikit-learn
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report

# 1. 讀取資料並去重
df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)

# 2. 時間切分（Day 1 訓練、Day 2 驗證）
train_mask = df["Time"] < 86400
y = df["Class"].values

hour = (df["Time"] / 3600.0) % 24.0
X = df.drop(columns=["Class", "Time"]).copy()
X["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
X["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
# 保留原始 Amount 以便樹直接切分 0 / 1.00 / 99.99 等關鍵金額點
X["is_amt_1"] = (df["Amount"] == 1.00).astype(int)
X["is_amt_0"] = (df["Amount"] == 0.00).astype(int)

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[~train_mask], y[~train_mask]

# 3. 建立並訓練 Random Forest
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=16,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

# 4. 評估
probs = model.predict_proba(X_test)[:, 1]
y_pred = (probs >= 0.5).astype(int)

print(f"PR-AUC  : {average_precision_score(y_test, probs):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, probs):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
