# 09. LightGBM / XGBoost（梯度提升決策樹）

## 簡介
- **類型**：監督式樹型集成（Gradient Boosting）
- **核心概念**：逐棵建立淺層決策樹以修正前幾輪的預測殘差，直接最佳化二元交叉熵（Log-loss），在表格資料上通常具備最高的精準度與極快速度。
- **適用 `creditcard.csv` 的理由**：
  - 表格型詐欺偵測的**實務主力首選**；無須特徵縮放、對厚尾極端值完全免疫。
  - 能精細學出非線性交互作用（例如 `凌晨 02:00–04:00` + `Amount = 1.00 / 99.99` + `V14 < -4`）。
- **注意事項**：
  - 透過 `scale_pos_weight = n_neg / n_pos` 處理不平衡，但過大權重可能導致過度誤報，實務上常在 `1` 與 `n_neg / n_pos`（或 `sqrt(n_neg / n_pos)`）之間做驗證集調整。
  - 建議搭配 `early_stopping`（以 `average_precision` 監控）與限制樹深防止對僅有數百筆的正類過擬合。

## 安裝套件
```bash
pip install pandas numpy scikit-learn lightgbm
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
import lightgbm as lgb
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
X["is_amt_1"] = (df["Amount"] == 1.00).astype(int)
X["is_amt_0"] = (df["Amount"] == 0.00).astype(int)

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[~train_mask], y[~train_mask]

# 3. 計算類別權重（亦可用 sqrt(n_neg / n_pos) 避免過度放大誤報）
n_pos = (y_train == 1).sum()
n_neg = (y_train == 0).sum()
spw = np.sqrt(n_neg / n_pos)

# 4. 建立並訓練 LightGBM
model = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=6,
    min_child_samples=50,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=spw,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
model.fit(
    X_train,
    y_train,
    eval_set=[(X_test, y_test)],
    eval_metric="average_precision",
    callbacks=[lgb.early_stopping(50, verbose=False)],
)

# 5. 評估（實務上建議改以獨立驗證集做 early stopping，避免測試集樂觀估計）
probs = model.predict_proba(X_test)[:, 1]
y_pred = (probs >= 0.5).astype(int)

print(f"Best iter: {model.best_iteration_}")
print(f"PR-AUC   : {average_precision_score(y_test, probs):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, probs):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
