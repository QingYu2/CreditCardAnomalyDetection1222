# 01. Isolation Forest（孤立森林）

## 簡介
- **類型**：非監督式異常偵測（亦可僅用正常交易做半監督訓練）
- **核心概念**：透過隨機挑選特徵與切分點建立多棵孤立樹（Isolation Trees），位於稀疏區域的異常點平均需要**較少的切分次數（較短路徑）**即可被孤立。
- **適用 `creditcard.csv` 的理由**：
  - 訓練與推論速度快，不依賴距離計算或常態分佈假設。
  - 對 `V5`、`V7`、`V28` 等厚尾特徵穩健，無須強制縮放。
- **注意事項**：
  - 少數超大額的正常交易（如 `Amount = 25,691.16`）可能同時獲得偏高的異常分數，建議搭配業務規則或監督模型覆核。
  - `contamination` 可參考 EDA 詐欺率 `0.0017` 設定，但評估模型應使用連續異常分數計算 **PR-AUC**。

## 安裝套件
```bash
pip install pandas numpy scikit-learn
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report

# 1. 讀取資料並移除完全重複列（EDA 發現 1,081 筆重複）
df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)

# 2. 時間切分（Day 1 訓練、Day 2 驗證，避免時間洩漏）
train_mask = df["Time"] < 86400
y = df["Class"].values

# 3. 衍生特徵：週期小時 + log1p(Amount)，移除原始遞增流水 Time
hour = (df["Time"] / 3600.0) % 24.0
X = df.drop(columns=["Class", "Time"]).copy()
X["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
X["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
X["Amount"] = np.log1p(X["Amount"])

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[~train_mask], y[~train_mask]

# 4. 建立並訓練 Isolation Forest（非監督：不使用 y_train）
model = IsolationForest(
    n_estimators=200,
    max_samples="auto",
    contamination=0.0017,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train)

# 5. decision_function 越低越異常，取負號作為異常分數
scores = -model.decision_function(X_test)
y_pred = (model.predict(X_test) == -1).astype(int)

print(f"PR-AUC  : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, scores):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
