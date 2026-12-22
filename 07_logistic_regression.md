# 07. Logistic Regression（邏輯斯迴歸）

## 簡介
- **類型**：監督式線性分類（處理極度不平衡搭配 `class_weight="balanced"`）
- **核心概念**：以線性組合加 Sigmoid 函數輸出詐欺機率，結構簡潔、收斂快、**可解釋性最佳**（可直接檢視各特徵權重）。
- **適用 `creditcard.csv` 的理由**：
  - EDA 顯示 `V14`、`V4`、`V12`、`V11`、`V10`、`V3` 各自單特徵分離度即達 `0.91–0.95`，且 `V1–V28` 彼此正交無共線性，線性模型就能打出非常強的監督基準。
- **注意事項**：
  - 務必使用 `RobustScaler` + `log1p(Amount)`，防止超大額正常交易主導梯度。
  - `class_weight="balanced"` 會放大正類預測機率，建議另外透過 **Precision-Recall 曲線**挑選合適的業務閾值，而非死守 `0.5`。

## 安裝套件
```bash
pip install pandas numpy scikit-learn
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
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
X["Amount"] = np.log1p(X["Amount"])

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[~train_mask], y[~train_mask]

# 3. 建立 Pipeline 並訓練
model = make_pipeline(
    RobustScaler(),
    LogisticRegression(
        class_weight="balanced",
        C=0.5,
        max_iter=1000,
        random_state=42,
    ),
)
model.fit(X_train, y_train)

# 4. 評估
probs = model.predict_proba(X_test)[:, 1]
y_pred = (probs >= 0.5).astype(int)

print(f"PR-AUC  : {average_precision_score(y_test, probs):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, probs):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
