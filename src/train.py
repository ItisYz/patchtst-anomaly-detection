import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from src.patchtst import PatchTSTAE
from src.dataset import TimeSeriesDataset

WINDOW = 24
BATCH_SIZE = 64
EPOCHS = 15
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv("data/ec2_cpu_utilization_5f5533.csv")
series = df["value"].values.astype(np.float32)

# 前8000条作为训练集（正常数据）
train_series = series[:8000]
# 全局归一化参数
mean, std = train_series.mean(), train_series.std()
train_norm = (train_series - mean) / std

ds = TimeSeriesDataset(train_norm, window_len=WINDOW)
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

model = PatchTSTAE(window_len=WINDOW, patch_size=4, stride=4, d_model=64, nhead=2, n_layers=2).to(DEVICE)
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)

model.train()
for epoch in range(EPOCHS):
    total_loss = 0.0
    for x in loader:
        x = x.unsqueeze(-1).to(DEVICE)
        recon = model(x)
        loss = loss_fn(recon, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1:02d}, Loss: {total_loss/len(loader):.6f}")

# 计算训练集重构误差，得到阈值
model.eval()
train_errors = []
with torch.no_grad():
    for x in loader:
        x = x.unsqueeze(-1).to(DEVICE)
        recon = model(x)
        mse = torch.mean((recon-x)**2, dim=(1,2)).cpu().numpy()
        train_errors.extend(mse)

train_errors = np.array(train_errors)
threshold = float(train_errors.mean() + 3 * train_errors.std())
print(f"训练集误差均值: {train_errors.mean():.6f}, 阈值(mean+3σ): {threshold:.6f}")

# 保存模型 + 归一化参数 + 阈值
torch.save({
    "model_state": model.state_dict(),
    "mean": mean,
    "std": std,
    "threshold": threshold
}, "weights/patchtst_ae.pt")
print("✅ 模型与参数保存完成 weights/patchtst_ae.pt")
