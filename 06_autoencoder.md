# 06. Autoencoder（自編碼器）

## 簡介
- **類型**：半監督式深度學習異常偵測（僅以正常交易訓練）
- **核心概念**：將輸入特徵壓縮至低維瓶頸層（latent space）後再還原。模型只學過「如何重建正常交易」，因此詐欺交易在推論時會產生較高的**重建誤差**。
- **適用 `creditcard.csv` 的理由**：
  - 能捕捉 `V1–V28` 與 `Amount` / `hour` 之間的**非線性交互關係**。
  - 若搭配 `HuberLoss`（取代 MSE），能降低少數大額正常交易極端值對梯度與損失的過度主導。
- **注意事項**：
  - 務必使用 `RobustScaler` + `log1p(Amount)`，且僅在訓練集 `fit`。
  - 若想進一步提升穩定度，可延伸為 VAE（變分自編碼器）並加入 Dropout 與 Early Stopping。

## 安裝套件
```bash
pip install pandas numpy scikit-learn torch
```

## 範例程式碼
```python
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import average_precision_score, roc_auc_score

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 讀取資料並去重
df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)
train_mask = df["Time"] < 86400
y = df["Class"].values

hour = (df["Time"] / 3600.0) % 24.0
X = df.drop(columns=["Class", "Time"]).copy()
X["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
X["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
X["Amount"] = np.log1p(X["Amount"])

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[~train_mask], y[~train_mask]

# 2. 僅以正常交易擬合 RobustScaler
scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train[y_train == 0]).astype(np.float32)
X_test_s = scaler.transform(X_test).astype(np.float32)

loader = DataLoader(TensorDataset(torch.from_numpy(X_train_s)), batch_size=512, shuffle=True)

# 3. 定義 Autoencoder
in_dim = X_train_s.shape[1]

class Autoencoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 24), nn.SiLU(),
            nn.Linear(24, 12), nn.SiLU(),
            nn.Linear(12, 6), nn.SiLU(),
            nn.Linear(6, 12), nn.SiLU(),
            nn.Linear(12, 24), nn.SiLU(),
            nn.Linear(24, dim),
        )

    def forward(self, x):
        return self.net(x)

model = Autoencoder(in_dim).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.HuberLoss(delta=1.0)

# 4. 訓練
model.train()
for epoch in range(15):
    total_loss = 0.0
    for (bx,) in loader:
        bx = bx.to(device)
        optimizer.zero_grad()
        loss = criterion(model(bx), bx)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(bx)
    print(f"Epoch {epoch + 1:02d} | loss={total_loss / len(X_train_s):.5f}")

# 5. 以重建誤差（Huber per sample）作為異常分數
model.eval()
with torch.no_grad():
    tx = torch.from_numpy(X_test_s).to(device)
    recon = model(tx)
    scores = nn.functional.huber_loss(recon, tx, reduction="none", delta=1.0).mean(dim=1).cpu().numpy()

print(f"PR-AUC  : {average_precision_score(y_test, scores):.4f}")
print(f"ROC-AUC : {roc_auc_score(y_test, scores):.4f}")
```
