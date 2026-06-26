"""诊断：模型规模 vs 数据量对性能的影响（修复版）"""
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---- 数据加载（与 train_cnn.py 完全一致） ----
data = np.load('mpdata/dataset_merged.npz')
params = data['params']
targets = data['strain_energy'].copy()
mask = ~np.isnan(targets)
X_raw, y_raw = params[mask], targets[mask]

n = X_raw.shape[0]
n_cells = X_raw.shape[1] // 2
gs = int(np.sqrt(n_cells))
tt = X_raw[:, :n_cells].reshape(n, gs, gs) / 1.2
rr = (X_raw[:, n_cells:].reshape(n, gs, gs) - 2.0) / 1.0
X = torch.from_numpy(np.stack([tt, rr], axis=1).astype(np.float32))
y = torch.from_numpy(y_raw.astype(np.float32))

torch.manual_seed(42)
np.random.seed(42)
n_val = int(len(y) * 0.2)
idx = torch.randperm(len(y))
X_train_all, X_val = X[idx[n_val:]], X[idx[:n_val]]
y_train_all, y_val = y[idx[n_val:]], y[idx[:n_val]]

mean = y_train_all.mean()
std = y_train_all.std()
y_val_norm = (y_val - mean) / std

device = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f'Total valid: {n}, Train: {len(y_train_all)}, Val: {len(y_val)}')
print(f'StrainEnergy: mean={mean:.2f}, std={std:.2f}\n')


def train_one(model, X_tr, y_tr, seed=42):
    """训练并返回去归一化的验证集指标，使用最佳模型"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    y_tr_norm = (y_tr - mean) / std
    n_params = sum(p.numel() for p in model.parameters())
    model = model.to(device)

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr_norm), batch_size=32, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_val, y_val_norm), batch_size=32)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=0.5, patience=40, min_lr=1e-6)
    crit = nn.MSELoss()

    best_val = float('inf')
    best_state = None
    patience = 120
    patience_ctr = 0
    best_epoch = 0

    for ep in range(1, 401):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            crit(model(xb.to(device)).squeeze(-1), yb.to(device)).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = sum(crit(model(xb.to(device)).squeeze(-1), yb.to(device)).item() * xb.size(0)
                           for xb, yb in va_loader) / len(y_val_norm)
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
            best_epoch = ep
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = model(X_val.to(device)).squeeze(-1).cpu()
    p_raw = p * std + mean
    mae = (p_raw - y_val).abs().mean().item()
    r2 = 1 - ((p_raw - y_val)**2).sum() / ((y_val - mean)**2).sum()
    return n_params, mae, r2.item(), best_epoch


# ---- 模型定义 ----
class CNNBase(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(2, c1, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(c2, 1)
    def forward(self, x): return self.head(self.cnn(x))


class CNN6k(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(32, 1)
    def forward(self, x): return self.head(self.cnn(x))


class CNN82k(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x): return self.head(self.cnn(x))


# ====== 实验 1: 不同模型规模 ======
print('=== Experiment 1: Model scale (1600 train) ===')
for name, model_cls in [('419p',   lambda: CNNBase(4, 9)),
                         ('955p',   lambda: CNNBase(6, 15)),
                         ('6.0k',   lambda: CNN6k()),
                         ('82.4k',  lambda: CNN82k())]:
    n_p, mae, r2, ep = train_one(model_cls(), X_train_all, y_train_all, seed=42)
    print(f'  {name:>6s}: params={n_p:>6,}  MAE={mae:.3f}  R2={r2:.4f}  best_ep={ep}')

# ====== 实验 2: 不同数据量 (419p CNN) ======
print()
print('=== Experiment 2: Data quantity (419p CNN) ===')
for frac in [0.05, 0.1, 0.25, 0.5, 1.0]:
    n_tr = max(int(len(y_train_all) * frac), 8)
    n_p, mae, r2, ep = train_one(CNNBase(4, 9), X_train_all[:n_tr], y_train_all[:n_tr], seed=42)
    print(f'  {n_tr:5d} samples:  MAE={mae:.3f}  R2={r2:.4f}  best_ep={ep}')
