#!/usr/bin/env python3
"""
CNN 手性蜂窝代理模型训练（PyTorch）

输入: (7, 7, 2) — 49 胞元 × (tt, rr)，归一化到 [0, 1]
输出: 总应变能 strain_energy (J)

用法:
  python src/train_cnn.py                          # 默认参数
  python src/train_cnn.py --epochs 500 --lr 5e-4   # 自定义训练参数
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt


# ============================================================
# 数据
# ============================================================
def load_data(npz_path='dataset.npz'):
    data = np.load(npz_path)
    params = data['params']                    # (N, 98)
    targets = data['strain_energy'].copy()     # (N,)

    mask = ~np.isnan(targets)
    X_raw = params[mask]
    y_raw = targets[mask]

    n = X_raw.shape[0]
    n_cells = X_raw.shape[1] // 2
    grid_size = int(np.sqrt(n_cells))
    tt = X_raw[:, :n_cells].reshape(n, grid_size, grid_size)
    rr = X_raw[:, n_cells:].reshape(n, grid_size, grid_size)

    # 归一化输入到 [0, 1]
    tt_norm = tt / 1.2          # tt ∈ {0.4, 1.2}
    rr_norm = (rr - 2.0) / 1.0  # rr ∈ [2, 3) → [0, 1)
    X = np.stack([tt_norm, rr_norm], axis=1).astype(np.float32)  # (N, 2, 7, 7)

    return torch.from_numpy(X), torch.from_numpy(y_raw.astype(np.float32))


def normalize(y_train, y_val):
    mean = y_train.mean(dim=0, keepdim=True)
    std = y_train.std(dim=0, keepdim=True)
    return (y_train - mean) / std, (y_val - mean) / std, mean, std


# ============================================================
# CNN  ~2,399 参数量  (Optuna 优化)
#
#   Conv2d(2,10,k3,p1): 10*(2*9+1)   =   190
#   GELU
#   Conv2d(10,24,k3,p1): 24*(10*9+1) = 2,184
#   GELU
#   AdaptiveAvgPool2d(1)              →    24
#   Linear(24,1):        24*1+1       =    25
#   ─────────────────────────────────────────
#   Total                              2,399
# ============================================================
class ChiralCNN(nn.Module):
    def __init__(self, in_channels=2, grid_size=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 10, 3, padding=1),    # 190
            nn.GELU(),
            nn.Conv2d(10, 24, 3, padding=1),             # 2,184
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(24, 1)                     # 25

    def forward(self, x):
        return self.head(self.conv(x))


# ============================================================
# MLP  ~401 参数量
#
#   Flatten 98
#   Linear(98,4):  98*4+4 = 396
#   Linear(4,1):     4*1+1 =   5
#   ─────────────────────────────
#   Total                    401
# ============================================================
class ChiralMLP(nn.Module):
    def __init__(self, input_dim=98):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 4),                     # 396
            nn.ReLU(inplace=True),
            nn.Linear(4, 1),                             #   5
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 训练/评估
# ============================================================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch).squeeze(-1), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X_batch.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        pred = model(X_batch).squeeze(-1)
        total_loss += criterion(pred, y_batch).item() * X_batch.size(0)
    return total_loss / len(loader.dataset)


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='CNN 手性蜂窝代理模型训练')
    parser.add_argument('--data', default='dataset.npz', help='数据集路径')
    parser.add_argument('--epochs', type=int, default=400, help='训练轮数')
    parser.add_argument('--batch', type=int, default=48, help='批次大小')
    parser.add_argument('--lr', type=float, default=3.5e-3, help='学习率')
    parser.add_argument('--val-split', type=float, default=0.2, help='验证集比例')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--output', default='cnn_model.pt', help='模型保存路径')
    parser.add_argument('--mlp', action='store_true', help='使用 MLP 架构')
    args = parser.parse_args()

    # 查找数据集
    data_path = args.data
    for alt in [data_path, os.path.join('mpdata', args.data), os.path.join('..', 'mpdata', args.data)]:
        if os.path.exists(alt):
            data_path = alt
            break
    else:
        print(f'未找到数据集: {args.data}')
        sys.exit(1)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- 加载数据 ----
    print(f'加载数据: {data_path}')
    X, y = load_data(data_path)
    print(f'  有效样本: {len(y)}')
    print(f'  设备: {device}')

    n_val = int(len(y) * args.val_split)
    idx = torch.randperm(len(y))
    X_train, X_val = X[idx[n_val:]], X[idx[:n_val]]
    y_train, y_val = y[idx[n_val:]], y[idx[:n_val]]

    y_train_norm, y_val_norm, y_mean, y_std = normalize(y_train, y_val)
    print(f'  训练: {len(y_train)}, 验证: {len(y_val)}')
    print(f'  StrainEnergy: mean={y_mean.item():.4e}, std={y_std.item():.4e}')

    # ---- 模型 ----
    if args.mlp:
        X_train = X_train.reshape(len(X_train), -1)
        X_val = X_val.reshape(len(X_val), -1)
        model = ChiralMLP().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'\n架构: MLP  参数量: {n_params}')
        for i, layer in enumerate(model.net):
            if isinstance(layer, nn.Linear):
                print(f'  Linear {i}: {sum(p.numel() for p in layer.parameters())}')
    else:
        model = ChiralCNN().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'\n架构: CNN  参数量: {n_params}')
        print(f'  卷积层: {sum(p.numel() for p in model.conv.parameters())}')
        print(f'  全连接: {sum(p.numel() for p in model.head.parameters())}')

    train_loader = DataLoader(TensorDataset(X_train, y_train_norm),
                              batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val_norm),
                            batch_size=args.batch, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=40, min_lr=1e-6)

    # ---- 训练循环 ----
    best_val_loss = float('inf')
    best_epoch = 0
    patience = 120
    patience_counter = 0
    history = {'train': [], 'val': []}

    print(f'\n开始训练 ({args.epochs} epochs)...')
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        history['train'].append(train_loss)
        history['val'].append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), args.output)
        else:
            patience_counter += 1

        if epoch % 50 == 0 or epoch == 1:
            print(f'  [{epoch:4d}/{args.epochs}]  train_loss={train_loss:.4e}  '
                  f'val_loss={val_loss:.4e}  lr={optimizer.param_groups[0]["lr"]:.2e}')

        if patience_counter >= patience:
            print(f'\n早停 @ epoch {epoch} (best={best_epoch}, val_loss={best_val_loss:.4e})')
            break

    # ---- 最终评估 ----
    model.load_state_dict(torch.load(args.output, weights_only=True))
    model.eval()
    with torch.no_grad():
        y_pred_norm = model(X_val.to(device)).cpu().squeeze(-1)
    y_pred = y_pred_norm * y_std + y_mean
    y_true = y_val
    y_mean_cpu = y_mean.cpu()
    y_std_cpu = y_std.cpu()

    mae = (y_true - y_pred).abs().mean().item()
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_mean_cpu) ** 2).sum()
    r2 = 1 - ss_res / ss_tot
    print(f'\nStrain Energy:  MAE={mae:.4e}  R2={r2.item():.4f}')

    # ---- 绘图 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['train'], label='train')
    axes[0].plot(history['val'], label='val')
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].set_title(f'Training History  (best epoch={best_epoch})')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_true.numpy(), y_pred.numpy(), s=8, alpha=0.4, label='StrainEnergy')
    all_vals = np.concatenate([y_true.numpy().flatten(), y_pred.numpy().flatten()])
    lims = [all_vals.min(), all_vals.max()]
    axes[1].plot(lims, lims, 'k--', alpha=0.3)
    axes[1].set_xlabel('True')
    axes[1].set_ylabel('Predicted')
    axes[1].set_title(f'Strain Energy  (R2={r2.item():.3f})')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig('training_curves.png', dpi=150)
    print(f'\n模型: {args.output}  曲线: training_curves.png')

    return model, history


if __name__ == '__main__':
    main()
