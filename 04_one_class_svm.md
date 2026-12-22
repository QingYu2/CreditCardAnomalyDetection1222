# 04. One-Class SVM（單類支援向量機，核近似加速版）

## 簡介
- **類型**：半監督式異常偵測（僅以正常交易 `Class = 0` 訓練）
- **核心概念**：將正常交易透過核函數映射到高維空間，學習能包圍多數正常樣本的緊緻邊界；落在邊界外的點即視為異常。
- **適用 `creditcard.csv` 的理由**：
  - 本資料集正常樣本極多（`99.83%`），非常適合建立「正常行為邊界」。
- **注意事項**：
  - 標準 `OneClassSVM` 時間複雜度為 `O(n²)`–`O(n³)`，不適合直接跑十餘萬筆。
  - 範例改用 **`Nystroem`（RBF 核近似）+ `SGDOneClassSVM`**，速度可達線性等級；並搭配 `RobustScaler` 減少極端厚尾對邊界的干擾。

## 安裝套件
```bash
pip install pandas numpy scikit-learn
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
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

# 3. 半監督：僅用訓練集的正常交易擬合
X_train_normal = X_train[y_train == 0]

model = make_pipeline(
    RobustScaler(),
    Nystroem(kernel="rbf", gamma=0.02, n_components=500, random_state=42),
    SGDOneClassSVM(nu=0.01, random_state=42),
)
model.fit(X_train_normal)

# 4. decision_function 越低越異常，取負號作為異常分數
scores = -model.decision_function(X_test)
y_pred = (model.predict(X_test) == -1).astype(int)

print(f"PR-AUC  : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, scores):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
