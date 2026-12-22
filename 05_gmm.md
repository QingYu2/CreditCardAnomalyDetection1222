# 05. Gaussian Mixture Model（GMM，高斯混合模型）

## 簡介
- **類型**：半監督式機率密度異常偵測（僅以正常交易訓練）
- **核心概念**：假設正常交易是由 `K` 個多變量高斯分佈混合而成，利用 EM 演算法估計機率密度；**對數似然（log-likelihood）越低**的交易越可能是異常。
- **適用 `creditcard.csv` 的理由**：
  - 相比單一馬氏距離，GMM 能同時描述不同交易型態（例如小額日常消費、一般刷卡、高額帳單）。
- **注意事項**：
  - EDA 顯示 `V1–V28` 超額峰度極高（數百），直接套用高斯假設效果會打折；建議先用 **`PowerTransformer(method="yeo-johnson")`** 將特徵拉近常態分佈。
  - 可透過 **BIC / 驗證集 PR-AUC** 挑選元件數 `n_components`。

## 安裝套件
```bash
pip install pandas numpy scikit-learn
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PowerTransformer
from sklearn.metrics import average_precision_score, roc_auc_score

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

# 3. 僅用正常交易擬合 Yeo-Johnson 轉換（處理高偏態／厚尾）與 GMM
X_train_normal = X_train[y_train == 0]
pt = PowerTransformer(method="yeo-johnson", standardize=True)
X_train_t = pt.fit_transform(X_train_normal)
X_test_t = pt.transform(X_test)

# 4. 訓練 GMM（reg_covar 可提升數值穩定性）
model = GaussianMixture(
    n_components=5,
    covariance_type="full",
    reg_covar=1e-4,
    random_state=42,
)
model.fit(X_train_t)

# 5. score_samples 為 log-density，越低越異常
scores = -model.score_samples(X_test_t)
threshold = np.quantile(-model.score_samples(X_train_t), 0.9983)
y_pred = (scores >= threshold).astype(int)

print(f"PR-AUC  : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, scores):.4f}")
print(f"Flagged : {y_pred.sum()} / {len(y_pred)}")
```
