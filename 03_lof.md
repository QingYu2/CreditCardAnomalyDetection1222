# 03. Local Outlier Factor（LOF，局部離群因子）

## 簡介
- **類型**：非監督式／半監督式異常偵測（`novelty=True` 時可對新樣本推論）
- **核心概念**：比較每個樣本與其 `k` 個最近鄰的**局部可達密度**；若自身密度顯著低於鄰居，代表屬於局部孤立點。
- **適用 `creditcard.csv` 的理由**：
  - 能抓住「數值整體不算極端、但與周圍正常交易明顯不同」的局部異常（例如 `$0–$1` 小額測試刷卡搭配異常主成分）。
- **注意事項**：
  - **距離型演算法必須先縮放**：因 `V1–V28` 厚尾嚴重，請使用 `RobustScaler`（僅在訓練集 `fit`）。
  - 計算複雜度偏高（近鄰搜尋在 14 萬筆訓練集上較耗時）；實務上建議先只用 `V` 核心特徵或對正常交易進行適量抽樣測試。

## 安裝套件
```bash
pip install pandas numpy scikit-learn
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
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

# 3. 僅用訓練集正常樣本擬合縮放器與 LOF（可調整 sample_size 以加速）
X_train_normal = X_train[y_train == 0]
scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train_normal)
X_test_s = scaler.transform(X_test)

rng = np.random.default_rng(42)
sample_idx = rng.choice(len(X_train_s), size=min(40000, len(X_train_s)), replace=False)

# 4. 建立並訓練 LOF（novelty=True 以支援新資料 predict / score_samples）
model = LocalOutlierFactor(
    n_neighbors=35,
    contamination=0.0017,
    novelty=True,
    n_jobs=-1,
)
model.fit(X_train_s[sample_idx])

# 5. score_samples 越低越異常，取負號作為異常分數
scores = -model.score_samples(X_test_s)
y_pred = (model.predict(X_test_s) == -1).astype(int)

print(f"PR-AUC  : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, scores):.4f}")
print(classification_report(y_test, y_pred, digits=4))
```
