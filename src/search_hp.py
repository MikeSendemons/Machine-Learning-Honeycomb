"""
CNN 超参数贝叶斯优化 — Optuna TPE + MedianPruner

目标: 在 ~2k 参数约束下最大化应变能预测 R²
用法: python src/search_hp.py
"""

import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import optuna
from optuna.trial import TrialState
import time

# ============================================================
# 数据加载
# ============================================================
data = np.load('mpdata/dataset.npz')
params = data['params']
targets = data['strain_energy'].copy()
mask = ~np.isnan(targets)
X_raw, y_raw = params[mask], targets[mask]

n = X_raw.shape[0]
gs = 7
tt = X_raw[:, :49].reshape(n, gs, gs) / 1.2
rr = (X_raw[:, 49:].reshape(n, gs, gs) - 2.0) / 1.0
X = torch.from_numpy(np.stack([tt, rr], axis=1).astype(np.float32))
y = torch.from_numpy(y_raw.astype(np.float32))

torch.manual_seed(42)
np.random.seed(42)
n_val = int(n * 0.2)
idx = torch.randperm(n)
X_train_all, X_val = X[idx[n_val:]], X[idx[:n_val]]
y_train_all, y_val = y[idx[n_val:]], y[idx[:n_val]]

y_mean = y_train_all.mean()
y_std = y_train_all.std()
y_val_norm = (y_val - y_mean) / y_std

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Train: {len(y_train_all)}, Val: {len(y_val)}  |  '
      f'Target mean={y_mean:.2f}, std={y_std:.2f}  |  Device: {device}\n')


# ============================================================
# 参数计算
# ============================================================
def count_params(n_layers, c1, c2, c3, k):
    p = c1 * (2 * k * k + 1)                       # Conv1
    p += c2 * (c1 * k * k + 1)                      # Conv2
    if n_layers == 3:
        p += c3 * (c2 * k * k + 1)                  # Conv3
        last_c = c3
    else:
        last_c = c2
    p += last_c + 1                                  # Linear
    return p


def get_activation(name):
    if name == 'relu':
        return nn.ReLU(inplace=True)
    elif name == 'gelu':
        return nn.GELU()
    elif name == 'leaky_relu':
        return nn.LeakyReLU(0.1, inplace=True)


def build_model(n_layers, c1, c2, c3, k, act_name):
    """动态构建 CNN，保持 7×7 空间分辨率"""
    layers = []
    in_c = 2
    channels = [c1, c2] + ([c3] if n_layers == 3 else [])

    for ch in channels:
        layers.append(nn.Conv2d(in_c, ch, k, padding=k // 2))
        layers.append(get_activation(act_name))
        in_c = ch

    layers.append(nn.AdaptiveAvgPool2d(1))
    layers.append(nn.Flatten())
    conv = nn.Sequential(*layers)
    head = nn.Linear(channels[-1], 1)

    return ChiralCNNDynamic(conv, head)


class ChiralCNNDynamic(nn.Module):
    def __init__(self, conv, head):
        super().__init__()
        self.conv = conv
        self.head = head

    def forward(self, x):
        return self.head(self.conv(x))


# ============================================================
# Optuna Objective
# ============================================================
def objective(trial):
    # --- 采样超参数 ---
    n_layers = trial.suggest_int('n_layers', 2, 3)
    c1 = trial.suggest_int('c1', 4, 16)
    c2 = trial.suggest_int('c2', 8, 48)

    if n_layers == 3:
        c3 = trial.suggest_int('c3', 8, 64)
    else:
        c3 = 0

    k = trial.suggest_int('kernel', 3, 5, step=2)
    act_name = trial.suggest_categorical('act', ['relu', 'gelu', 'leaky_relu'])
    lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
    optim_name = trial.suggest_categorical('optim', ['adam', 'adamw'])
    batch_size = trial.suggest_categorical('batch', [16, 32, 48, 64])

    # --- 参数约束 ---
    n_params = count_params(n_layers, c1, c2, c3, k)
    if n_params < 1600 or n_params > 2400:
        raise optuna.TrialPruned(f'params={n_params} out of [1600, 2400]')

    # --- 构建模型 ---
    torch.manual_seed(trial.number)  # 不同 trial 不同初始化
    model = build_model(n_layers, c1, c2, c3, k, act_name).to(device)

    # --- 训练子集（80% train） ---
    torch.manual_seed(42)
    n_sub = int(len(y_train_all) * 0.9)
    sub_idx = torch.randperm(len(y_train_all))
    X_tr = X_train_all[sub_idx[:n_sub]]
    y_tr = y_train_all[sub_idx[:n_sub]]
    y_tr_norm = (y_tr - y_mean) / y_std

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr_norm),
                           batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_val, y_val_norm),
                           batch_size=batch_size)

    if optim_name == 'adam':
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    crit = nn.MSELoss()
    patience = 100
    best_val = float('inf')
    best_state = None
    patience_ctr = 0

    for ep in range(1, 251):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            crit(model(xb.to(device)).squeeze(-1), yb.to(device)).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = sum(crit(model(xb.to(device)).squeeze(-1), yb.to(device)).item()
                           * xb.size(0) for xb, yb in va_loader) / len(y_val_norm)

        # Optuna pruning
        if ep >= 40 and ep % 20 == 0:
            trial.report(val_loss, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                break

    # --- 恢复最佳，计算 R² ---
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = model(X_val.to(device)).squeeze(-1).cpu()
    p_raw = p * y_std + y_mean
    r2 = 1 - ((p_raw - y_val) ** 2).sum() / ((y_val - y_mean) ** 2).sum()

    trial.set_user_attr('params', n_params)
    trial.set_user_attr('best_ep', ep - patience_ctr)
    trial.set_user_attr('mae', (p_raw - y_val).abs().mean().item())

    return r2.item()


# ============================================================
# Main
# ============================================================
def main():
    print('=== Optuna Hyperparameter Search ===')
    print(f'Budget: 1600-2400 params, Trials: 50, Epochs: 250\n')

    sampler = optuna.samplers.TPESampler(n_startup_trials=10, seed=42)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=10, n_warmup_steps=40, interval_steps=20)

    study = optuna.create_study(
        direction='maximize', sampler=sampler, pruner=pruner,
        study_name='cnn_hp_search')

    t0 = time.time()
    study.optimize(objective, n_trials=50, show_progress_bar=False)

    elapsed = time.time() - t0
    print(f'\n耗时: {elapsed/60:.1f} min')
    print(f'完成/剪枝: {len([t for t in study.trials if t.state==TrialState.COMPLETE])}'
          f' / {len([t for t in study.trials if t.state==TrialState.PRUNED])}')

    # --- Best ---
    best = study.best_trial
    print(f'\n=== Best Trial #{best.number} ===')
    print(f'R2={best.value:.4f}')
    for k, v in best.params.items():
        print(f'  {k}: {v}')
    print(f'  n_params: {best.user_attrs["params"]}')
    print(f'  best_ep: {best.user_attrs["best_ep"]}')
    print(f'  mae: {best.user_attrs["mae"]:.3f}')

    # --- Top-5 ---
    print(f'\n=== Top-5 Trials ===')
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value, reverse=True)
    for i, t in enumerate(completed[:5]):
        print(f'  #{i+1} R2={t.value:.4f}  params={t.user_attrs["params"]}'
              f'  ep={t.user_attrs["best_ep"]}  {t.params}')

    return study


if __name__ == '__main__':
    main()
