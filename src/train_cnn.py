#!/usr/bin/env python3
"""
手性蜂窝代理模型训练（PyTorch）— 每个力学量一个专属网络

输入: (2, 7, 7) — 49 胞元 × (tt, rr)，归一化到 [0, 1]
输出: 单目标，由 --target 指定。三个力学量各用一个参数规模/结构不同的网络：

  · strain_energy → ResChiralCNN  (~31k, 残差 + SE + GAP/GMP + 物理辅助特征)
  · E_eff         → EeffCNN       (~12k, 3 层卷积 + BN + GAP/GMP + 物理辅助特征)
  · poisson       → PoissonCNN    (~5.6k, 3 层卷积 + RingPool 外圈分区池化)

设计动机:三量纲不同、可学性差异大,MIMO 共享主干会让应变能精度被拉低,故拆成
三个独立网络分别训练、各存各的权重。脚本按 --target 自动选对应架构。

数据集说明
  使用 dataset_clean.npz（4,500 个唯一真实样本，其中 3 个含 NaN 被掩码剔除）。
  它由 dataset_0610.npz(4000) + dataset_0521_500.npz(500) 去重合并而成——注意最早的
  dataset.npz(2000) 已被 dataset_0610 完整包含，故真实唯一样本仅 4,500。
  早期的 dataset_merged2.npz 因混入 2000 个 x 轴镜像样本 + 2000 个重复行，随机划分时
  造成训练/验证泄漏（验证集样本在训练集里有重复或镜像孪生），R² 被高估，故已弃用。
  如需镜像增强务必只对训练划分做镜像，绝不让镜像跨越 train/val 边界。

训练: Huber Loss + CosineAnnealingWarmRestarts + AdamW(wd=5e-4)

用法:
  python src/train_cnn.py                                  # 默认 strain_energy → ResChiralCNN
  python src/train_cnn.py --target E_eff                   # E_eff → EeffCNN
  python src/train_cnn.py --target poisson                 # poisson → PoissonCNN
  python src/train_cnn.py --target strain_energy --old-cnn # 基线 ChiralCNN（覆盖）
  python src/train_cnn.py --target strain_energy --mlp     # 基线 MLP（覆盖）
  python src/train_cnn.py --epochs 1000 --lr 5e-4          # 自定义超参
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
def load_data(npz_path='dataset.npz', target='strain_energy'):
    data = np.load(npz_path)
    params = data['params']                    # (N, 98)
    targets = data[target].copy()              # (N,)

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
    std = y_train.std(dim=0, keepdim=True).clamp_min(1e-8)
    return (y_train - mean) / std, (y_val - mean) / std, mean, std


def _aux_features(x):
    """从归一化输入提取全局物理统计量 (B, 4)。
    tt/rr 的均值刻画整体相对密度水平（直接关联有效刚度），
    标准差刻画参数分布的空间异质性（影响载荷重分布）。"""
    tt_flat = x[:, 0].flatten(1)                       # (B, 49)
    rr_flat = x[:, 1].flatten(1)                       # (B, 49)
    return torch.stack([
        tt_flat.mean(1), tt_flat.std(1),
        rr_flat.mean(1), rr_flat.std(1),
    ], dim=1)


# ============================================================
# SEBlock — Squeeze-and-Excitation 通道注意力
# ============================================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.GELU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * scale


# ============================================================
# ResidualBlock — 带 1×1 shortcut 和可选 SE 的残差块
# ============================================================
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, se_reduction=4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.se = SEBlock(out_ch, se_reduction) if se_reduction else nn.Identity()

        # 1×1 shortcut when channels differ
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + identity)
        return out


# ============================================================
# ResChiralCNN — 应变能专属网络 (~31k 参数)
#
# 设计依据（每一项都对应手性蜂窝压缩力学的一条物理认知）：
#
# 1) 卷积核 3×3 —— 最近邻力学耦合
#    手性蜂窝相邻胞元共享壁/韧带，某胞元的旋转变形会通过公共边
#    耦合到周围 8 个胞元。3×3 卷积核恰好覆盖"中心胞元 + 8 邻居"
#    = 一个最小力学相互作用单元。1×1 会丢失空间耦合；5×5 对 7×7
#    网格过度平滑且参数浪费。
#
# 2) 网络深度 —— 感受野必须覆盖整片网格
#    3×3 卷积(padding=1) 每层感受野 +2。strain_energy 是整体响应，
#    需让信息跨越 7×7 网格的载荷传递路径。Stem(1层) + 两个残差
#    Stage(各 2 卷积) 共 5 个卷积层 → 感受野 ≈ 11 ≥ 7，足以让任一
#    胞元"看到"对角胞元的长程耦合。再加深(如 7 层, 感受野 15)对
#    7×7 网格是冗余的——这正解释了为何 ~300k 的深模型在本数据集
#    上反而变差（容量浪费 + 过拟合）。
#
# 3) 通道数 2→16→24→32 —— 适配 2 个物理输入场
#    输入仅 (tt, rr) 两个物理场，适度展宽即可学到中间力学特征
#    (局部刚度、相对密度、耦合刚度)，无需上百通道。
#
# 4) 双全局池化 (GAP + GMP) —— 对应应变能的物理结构
#    应变能是广延量(可加)：总能量 ≈ Σ 局部能量密度。
#    · GAP 对所有胞元积分 → 刻画"整体平均能量密度"；
#    · GMP 取通道最大 → 捕捉刚度/应力集中的极值胞元(局部承载主导)。
#    二者拼接同时表达"平均响应"与"局部极值响应"。
#
# 5) 物理辅助特征 —— 显式注入已知标度律
#    有效刚度 K 随相对密度上升，而相对密度由 tt、rr 决定，故
#    U ≈ ½Kδ² 与全局 (tt_mean, rr_mean) 强相关。把这些全局统计量
#    直接拼接到回归头，提供强归纳偏置，并提升模型可解释性。
#
# 6) 精简版（抗过拟合）—— 4500 样本上 31k 参数明显过拟合(train/val 曲线早分叉、
#    val 缓回升)，故大幅瘦身:通道 8/12/16、去掉 SE 注意力(se_reduction=0)、dropout
#    提到 0.3。保留残差 + 双池化 + 物理辅助特征这些强归纳偏置。约 7.5k 参数。
#
#   Stem:   Conv2d(2,8,k3,p1) → BN → GELU                  → (8,7,7)
#   Stage1: ResidualBlock(8→12, no SE)                     → (12,7,7)
#   Stage2: ResidualBlock(12→16, no SE)                    → (16,7,7)
#   Pool:   [GAP(16) ‖ GMP(16) ‖ Aux(4)]                   → (36,)
#   Head:   Linear(36,16) → GELU → Dropout(0.3) → Linear(16,1)
# ============================================================
class ResChiralCNN(nn.Module):
    def __init__(self, in_channels=2, stem_ch=8, ch1=12, ch2=16,
                 se_reduction=0, dropout=0.3, n_aux=4):
        super().__init__()
        # Stem：将 2 个物理场升维到 stem_ch，建立初级局部特征
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_ch, 3, padding=1),
            nn.BatchNorm2d(stem_ch),
            nn.GELU(),
        )
        # 两段残差：逐级扩通道并扩大感受野，覆盖整片 7×7 网格
        self.stage1 = ResidualBlock(stem_ch, ch1, se_reduction)
        self.stage2 = ResidualBlock(ch1, ch2, se_reduction)
        # 双全局池化：平均(广延能量密度) + 最大(局部极值/应力集中)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.flatten = nn.Flatten()
        self.n_aux = n_aux
        # 回归头：拼接 [GAP, GMP, 物理辅助特征] → 单隐层 MLP
        head_in = ch2 * 2 + n_aux
        self.head = nn.Sequential(
            nn.Linear(head_in, ch2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ch2, 1),
        )

    def forward(self, x):
        aux = _aux_features(x)                             # 先从原始输入提取标度律特征
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        feat = torch.cat([
            self.flatten(self.avg_pool(x)),                # 整体平均能量密度
            self.flatten(self.max_pool(x)),                # 局部极值响应
            aux,                                           # 物理标度律特征
        ], dim=1)
        return self.head(feat)


# ============================================================
# EeffCNN — 有效刚度 E_eff 专属网络 (~3k 参数)
#
# 物理依据:有效模量主要由相对密度(由 tt、rr 决定)主导,是一个偏"标度律"的
# 全局量,空间长程耦合不如应变能关键。故相对 ResChiralCNN 大幅瘦身:
#   · 去掉残差/SE/BN,仅两层薄卷积学局部刚度特征;
#   · 保留 GAP+GMP 与物理辅助特征 (tt,rr 统计量)——这是 E_eff 的强先验;
#   · 单隐层回归头。
#
#   Conv2d(2,12,k3,p1) → GELU                              → (12,7,7)
#   Conv2d(12,20,k3,p1) → GELU                             → (20,7,7)
#   Pool:  [GAP(20) ‖ GMP(20) ‖ Aux(4)]                    → (44,)
#   Head:  Linear(44,20) → GELU → Dropout(0.2) → Linear(20,1)
# ============================================================
# 精简说明:曾扩到 ~12k(3 层卷积+BN)但 R² 仅 +0.008,在 4500 样本上过拟合。E_eff 是
# 相对密度主导的"标度律"全局量、信号干净,2 层薄卷积 + GAP/GMP + 物理辅助特征(强先验)
# 已足够,故回到最精简的 ~3.3k 版本,dropout 提到 0.2。
# ============================================================
class EeffCNN(nn.Module):
    def __init__(self, in_channels=2, ch1=12, ch2=20, n_aux=4, dropout=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, ch1, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch1, ch2, 3, padding=1),
            nn.GELU(),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.flatten = nn.Flatten()
        self.n_aux = n_aux
        head_in = ch2 * 2 + n_aux
        self.head = nn.Sequential(
            nn.Linear(head_in, ch2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ch2, 1),
        )

    def forward(self, x):
        aux = _aux_features(x)
        f = self.conv(x)
        feat = torch.cat([
            self.flatten(self.avg_pool(f)),
            self.flatten(self.max_pool(f)),
            aux,
        ], dim=1)
        return self.head(feat)


# ============================================================
# RingPool — 外圈/内部分区池化（泊松比专用的物理先验池化）
#
# 数据集后处理(simulation_core.py)中泊松比的测量方式:
#   ε_x = mean(右边界胞元 U1) / (x_number·l)          ← 轴向(加载边)
#   ε_y = (mean(上边界 U2) − mean(下边界 U2)) / (y·l)   ← 横向(自由边)
#   poisson = −ε_y / ε_x
# 即泊松比完全由"最外圈胞元"(7×7 网格的边界 24 胞)的位移决定,内部胞元只通过
# 载荷重分布间接影响。普通 GAP 把 49 胞均等平均,会稀释这条边界信号。
#
# RingPool 把特征图按到边界距离分成两区分别池化,显式放大外圈信号:
#   · 外圈(border, 24 胞): 取 avg 和 max —— 均值刻画整体侧向膨胀,max 捕捉
#                          自由边的极值变形(泊松比对边界最敏感处);
#   · 内部(inner 5×5, 25 胞): 仅 avg —— 作为载荷重分布的背景项。
# 池化输出维度从 C 扩为 3C，把"哪些胞元决定泊松比"这一先验交给回归头自适应加权。
# ============================================================
class RingPool(nn.Module):
    def __init__(self, grid_size=7):
        super().__init__()
        ring = torch.zeros(grid_size, grid_size)
        ring[0, :] = 1.0
        ring[-1, :] = 1.0
        ring[:, 0] = 1.0
        ring[:, -1] = 1.0                                   # 最外圈 24 胞
        interior = 1.0 - ring                               # 内部 5×5 = 25 胞
        self.register_buffer('ring', ring.view(1, 1, grid_size, grid_size))
        self.register_buffer('interior', interior.view(1, 1, grid_size, grid_size))

    def forward(self, x):                                   # x: (B, C, 7, 7)
        ring_avg = (x * self.ring).sum(dim=(2, 3)) / self.ring.sum()
        ring_max = x.masked_fill(self.ring == 0, float('-inf')).amax(dim=(2, 3))
        int_avg = (x * self.interior).sum(dim=(2, 3)) / self.interior.sum()
        return torch.cat([ring_avg, ring_max, int_avg], dim=1)   # (B, 3C)


def _ring_input_features(x, grid_size=7):
    """从原始输入直接抽取"最外圈胞元"的 tt/rr 统计量 (B, 4)。
    泊松比由边界胞元位移决定,故外圈 (tt,rr) 是最直接的几何先验。从原始输入提取,
    绕开卷积零填充对边界特征的污染。"""
    ring = torch.zeros(grid_size, grid_size, device=x.device)
    ring[0, :] = 1.0
    ring[-1, :] = 1.0
    ring[:, 0] = 1.0
    ring[:, -1] = 1.0
    mask = ring.bool().view(-1)                            # (49,)
    tt = x[:, 0].flatten(1)[:, mask]                       # (B, 24) 外圈 tt
    rr = x[:, 1].flatten(1)[:, mask]                       # (B, 24) 外圈 rr
    return torch.stack([tt.mean(1), tt.std(1),
                        rr.mean(1), rr.std(1)], dim=1)


# ============================================================
# PoissonCNN — 泊松比 poisson 专属网络 (~2.5k 参数, 精简版)
#
# 物理依据:泊松比是几何/变形模式效应(手性胞元的旋转-拉伸耦合),与整体相对密度
# 弱相关——MIMO 共享主干时它 R² 最低正源于此。故针对性地换一套归纳偏置,全部围绕
# "最外圈胞元决定泊松比"这条物理事实:
#   · 卷积用 replicate 填充 —— 避免零填充污染外圈胞元的边界特征(这正是早期
#     "在卷积输出边界上做 RingPool 反而变差"的根因);
#   · RingPool 取代普通 GAP —— 外圈(avg+max) 与内部(avg) 分区池化,放大边界信号;
#   · 额外注入外圈原始 (tt,rr) 统计量(_ring_input_features) —— 从输入直连回归头,
#     绕开卷积污染,给出最直接的边界几何先验;
#   · 不使用全局密度辅助特征(对 poisson 几乎无信息)。
# 结构刻意区别于 EeffCNN(更深、更窄、外圈分区池化 + 外圈输入特征)。
#
# 精简说明:窄通道 8/10/10、感受野仍≈7 覆盖全网格,dropout 提到 0.3 抗过拟合。
#   Conv2d(2,8,k3,p1,replicate)  → BN → GELU               → (8,7,7)
#   Conv2d(8,10,k3,p1,replicate) → BN → GELU               → (10,7,7)
#   Conv2d(10,10,k3,p1,replicate)→ BN → GELU               → (10,7,7)  感受野≈7
#   Pool:  RingPool → [ring_avg(10) ‖ ring_max(10) ‖ int_avg(10)]  → (30,)
#   Head:  Linear(30+4, 20) → GELU → Dropout(0.3) → Linear(20,1)
# ============================================================
class PoissonCNN(nn.Module):
    def __init__(self, in_channels=2, ch1=8, ch2=10, grid_size=7, dropout=0.3):
        super().__init__()
        self.grid_size = grid_size
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, ch1, 3, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(ch1),
            nn.GELU(),
            nn.Conv2d(ch1, ch2, 3, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(ch2),
            nn.GELU(),
            nn.Conv2d(ch2, ch2, 3, padding=1, padding_mode='replicate'),
            nn.BatchNorm2d(ch2),
            nn.GELU(),
        )
        self.pool = RingPool(grid_size)
        head_in = ch2 * 3 + 4                              # +4: 外圈原始 (tt,rr) 统计量
        self.head = nn.Sequential(
            nn.Linear(head_in, ch2 * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ch2 * 2, 1),
        )

    def forward(self, x):
        ring_in = _ring_input_features(x, self.grid_size)
        feat = torch.cat([self.pool(self.conv(x)), ring_in], dim=1)
        return self.head(feat)


# ============================================================
# ChiralCNN (旧版基线, 保留用于对比)  ~6,200 参数量
# ============================================================
class ChiralCNN(nn.Module):
    def __init__(self, in_channels=2, grid_size=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 20, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(20, 32, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        return self.head(self.conv(x))


# ============================================================
# MLP 基线  ~401 参数量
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


# 各力学量 → 专属网络的默认映射
TARGET_MODELS = {
    'strain_energy': ResChiralCNN,
    'E_eff': EeffCNN,
    'poisson': PoissonCNN,
}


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


def _r2(y_true, y_pred):
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return (1 - ss_res / ss_tot).item()


def train_member(args, X_train, y_train_norm, X_val, y_val_norm,
                 y_mean, y_std, y_val, device, seed, save_path, verbose):
    """训练单个模型并返回其在(固定)验证集上的反归一化预测 (1D, cpu)。
    集成时被多次调用,各成员仅初始化/训练随机种子不同,验证集划分与归一化统计共享。"""
    torch.manual_seed(seed)

    if args.mlp:
        Xtr, Xval = X_train.reshape(len(X_train), -1), X_val.reshape(len(X_val), -1)
        model = ChiralMLP().to(device)
    elif args.old_cnn:
        Xtr, Xval = X_train, X_val
        model = ChiralCNN().to(device)
    else:
        Xtr, Xval = X_train, X_val
        mkw = {} if args.dropout is None else {'dropout': args.dropout}
        model = TARGET_MODELS[args.target](**mkw).to(device)

    # bagging：各成员用 bootstrap 重采样(有放回)训练，制造成员间多样性以提升集成增益
    ytr = y_train_norm
    if args.bag:
        bag_idx = torch.randint(0, len(Xtr), (len(Xtr),),
                                generator=torch.Generator().manual_seed(seed))
        Xtr, ytr = Xtr[bag_idx], ytr[bag_idx]

    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f'\n架构: {type(model).__name__}（{args.target}）  参数量: {n_params}'
              + (f'  dropout={args.dropout}' if args.dropout is not None else ''))

    train_loader = DataLoader(TensorDataset(Xtr, ytr),
                              batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xval, y_val_norm),
                            batch_size=args.batch, shuffle=False)

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_loss, best_epoch, patience_counter = float('inf'), 0, 0
    patience = 200
    history = {'train': [], 'val': []}
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        history['train'].append(train_loss)
        history['val'].append(val_loss)
        scheduler.step()
        if val_loss < best_val_loss:
            best_val_loss, best_epoch, patience_counter = val_loss, epoch, 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
        if verbose and (epoch % 50 == 0 or epoch == 1):
            print(f'  [{epoch:4d}/{args.epochs}]  train_loss={train_loss:.4e}  '
                  f'val_loss={val_loss:.4e}  lr={optimizer.param_groups[0]["lr"]:.2e}')
        if patience_counter >= patience:
            break

    model.load_state_dict(torch.load(save_path, weights_only=True))
    model.eval()
    with torch.no_grad():
        y_pred_norm = model(Xval.to(device)).cpu().squeeze(-1)
    y_pred = y_pred_norm * y_std + y_mean
    return y_pred, history, best_epoch, best_val_loss


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='CNN 手性蜂窝代理模型训练（每力学量一专属网络）')
    parser.add_argument('--data', default='dataset_clean.npz', help='数据集路径')
    parser.add_argument('--target', default='strain_energy',
                        choices=['strain_energy', 'E_eff', 'poisson'],
                        help='预测目标(自动选用对应专属网络)')
    parser.add_argument('--epochs', type=int, default=400, help='训练轮数')
    parser.add_argument('--batch', type=int, default=48, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-3, help='学习率')
    parser.add_argument('--weight-decay', type=float, default=1e-3, help='AdamW 权重衰减')
    parser.add_argument('--dropout', type=float, default=None,
                        help='覆盖模型默认 dropout(抗过拟合调参用)')
    parser.add_argument('--val-split', type=float, default=0.2, help='验证集比例')
    parser.add_argument('--seed', type=int, default=42, help='随机种子(模型初始化/训练)')
    parser.add_argument('--split-seed', type=int, default=42, help='划分种子(固定验证集,便于集成)')
    parser.add_argument('--ensemble', type=int, default=1, help='集成成员数(>1 时对预测取平均)')
    parser.add_argument('--bag', action='store_true',
                        help='集成时各成员用 bootstrap 重采样训练(增加多样性)')
    parser.add_argument('--output', default=None,
                        help='模型保存路径(默认 cnn_<target>.pt)')
    parser.add_argument('--mlp', action='store_true', help='覆盖为 MLP 基线')
    parser.add_argument('--old-cnn', action='store_true', help='覆盖为旧版 ChiralCNN 基线')
    parser.add_argument('--augment', dest='augment', action='store_true', default=True,
                        help='对训练划分做 180° 旋转增强(默认开启)')
    parser.add_argument('--no-augment', dest='augment', action='store_false',
                        help='关闭 180° 旋转增强')
    args = parser.parse_args()

    output = args.output or f'cnn_{args.target}.pt'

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
    print(f'加载数据: {data_path}  目标: {args.target}')
    X, y = load_data(data_path, target=args.target)
    print(f'  有效样本: {len(y)}')
    print(f'  设备: {device}')

    n_val = int(len(y) * args.val_split)
    idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(args.split_seed))
    X_train, X_val = X[idx[n_val:]], X[idx[:n_val]]
    y_train, y_val = y[idx[n_val:]], y[idx[:n_val]]

    # ---- 180° 旋转增强（仅训练划分，避免泄漏）----
    # 正当旋转(proper rotation)保持手性;x 向压缩载荷在 180° 旋转下映射到自身
    # (右端加载↔左端加载),三个标量量(E_eff/poisson/strain_energy)严格不变,故标签照搬。
    # 与"镜像增强"(翻转手性、标签失真)有本质区别,见 dataset_clean 数据集说明。
    if args.augment:
        n_before = len(X_train)
        X_train = torch.cat([X_train, torch.flip(X_train, dims=[2, 3])], dim=0)
        y_train = torch.cat([y_train, y_train], dim=0)
        print(f'  180° 旋转增强: 训练 {n_before} → {len(X_train)}')

    y_train_norm, y_val_norm, y_mean, y_std = normalize(y_train, y_val)
    print(f'  训练: {len(y_train)}, 验证: {len(y_val)}')
    print(f'  {args.target}: mean={y_mean.item():.4e}, std={y_std.item():.4e}')

    # ---- 训练（单模型或集成）----
    K = max(1, args.ensemble)
    stem = os.path.splitext(output)[0]
    print(f'\n开始训练 ({args.epochs} epochs, 集成 K={K})...')
    preds, history0, be0 = [], None, 0
    for m in range(K):
        save_path = output if K == 1 else f'{stem}_m{m}.pt'
        y_pred_m, hist, best_epoch, best_vl = train_member(
            args, X_train, y_train_norm, X_val, y_val_norm,
            y_mean, y_std, y_val, device, seed=args.seed + m,
            save_path=save_path, verbose=(m == 0))
        preds.append(y_pred_m)
        r2_m = _r2(y_val, y_pred_m)
        print(f'  成员 {m}: best_epoch={best_epoch}  val_loss={best_vl:.4e}  R2={r2_m:.4f}')
        if m == 0:
            history0, be0 = hist, best_epoch

    y_pred = torch.stack(preds).mean(dim=0)        # 集成 = 各成员预测均值
    y_true = y_val

    mae = (y_true - y_pred).abs().mean().item()
    r2 = _r2(y_true, y_pred)
    tag = f'集成(K={K})' if K > 1 else '单模型'
    print(f'\n{args.target} [{tag}]:  MAE={mae:.4e}  R2={r2:.4f}')

    # ---- 绘图 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history0['train'], label='train')
    axes[0].plot(history0['val'], label='val')
    best_epoch = be0
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Huber Loss')
    axes[0].set_title(f'Training History  (best epoch={best_epoch})')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_true.numpy(), y_pred.numpy(), s=8, alpha=0.4, label=args.target)
    all_vals = np.concatenate([y_true.numpy().flatten(), y_pred.numpy().flatten()])
    lims = [all_vals.min(), all_vals.max()]
    axes[1].plot(lims, lims, 'k--', alpha=0.3)
    axes[1].set_xlabel('True')
    axes[1].set_ylabel('Predicted')
    axes[1].set_title(f'{args.target}  (R2={r2:.3f})')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    curve_path = f'training_curves_{args.target}.png'
    fig.savefig(curve_path, dpi=150)
    model_files = output if K == 1 else f'{stem}_m0..{K - 1}.pt'
    print(f'\n模型: {model_files}  曲线: {curve_path}')

    return y_pred, r2


if __name__ == '__main__':
    main()
