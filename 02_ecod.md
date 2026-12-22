# 02. ECOD（經驗累積分佈異常偵測）

## 簡介
- **類型**：非監督式異常偵測
- **核心概念**：針對每個特徵分別估計左尾與右尾的**經驗累積分佈函數（Empirical CDF）**，再將各特徵的尾端負對數機率相加作為總異常分數（免調參、運算極快）。
- **適用 `creditcard.csv` 的理由**：
  - ECOD 的獨立性假設與本資料集高度吻合：`V1–V28` 經 PCA 轉換後彼此線性正交（最大 `|r| = 2.29e-14`）。
  - 可自然處理 `V1–V28` 的極端厚尾（超額峰度達數百），不需要高斯假設。
- **注意事項**：
  - `Amount` 與 `V2`、`V5`、`V7` 仍有中度線性相關（如 `V2` vs `Amount = -0.53`），但 ECOD 仍非常適合作為高速非監督基準。
  - 幾乎無超參數，調整彈性不如樹模型或神經網路。

## 安裝套件
```bash
pip install pandas numpy scikit-learn pyod
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
from pyod.models.ecod import ECOD
from sklearn.metrics import average_precision_score, roc_auc_score, classification_report

# 1. 讀取資料並移除完全重複列
df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)

# 2. 時間切分（Day 1 訓練、Day 2 驗證）
train_mask = df["Time"] < 86400
y = df["Class"].values

# 3. 特徵工程
hour = (df["Time"] / 3600.0) % 24.0
X = df.drop(columns=["Class", "Time"]).copy()
X["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
X["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
X["Amount"] = np.log1p(X["Amount"])

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[~train_mask], y[~train_mask]

# 4. 建立並訓練 ECOD（免超參數，非監督訓練）
model = ECOD(contamination=0.0017, n_jobs=-1)
model.fit(X_train)

# 5. 評估（decision_function 越高越異常）
scores = model.decision_function(X_test)
y_pred = model.predict(X_test)

print(f"PR-AUC  : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, scores):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
