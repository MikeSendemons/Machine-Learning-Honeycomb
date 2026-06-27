#!/usr/bin/env python3
"""代理封装：物理参数进 → 物理性能出，屏蔽归一化细节。

供 NSGA-II 每代一次性向量化评价整个种群。

两种后端，自动识别：
  · multi（默认）—— 包裹三个**专属单输出网络**（EeffCNN / PoissonCNN / ResChiralCNN），
    各自反标准化后拼成 (M,3)。这是本仓库当前的最佳代理（每力学量一网络，精度优于
    MIMO 共享主干，见 train_cnn.py 顶部说明）。
  · mimo —— 若传入单个 MIMO checkpoint（dict 含 n_outputs>1），直接用一个三输出网络。
    为将来若改回 MIMO 预留无缝接口。

predict: (M,98) 物理参数 → (M,3) 物理性能，列顺序 = TARGET_KEYS。
"""

import os
import numpy as np
import torch

from constants import (GRID, N_CELLS, TARGET_KEYS, X_NORM, DATASET,
                       VAL_SPLIT, SPLIT_SEED, DEFAULT_CKPTS, TT_SET, RR_LO, RR_HI,
                       find_file)
from train_cnn import (TARGET_MODELS, ChiralCNN, ChiralMLP, load_data, normalize)


def _build_model(arch, n_outputs, target):
    """按 arch / target 实例化网络（默认架构忽略 n_outputs，单输出）。"""
    if arch == 'mlp':
        return ChiralMLP()
    if arch == 'old_cnn':
        return ChiralCNN()
    # 默认：每目标专属架构
    return TARGET_MODELS[target]()


class Surrogate:
    """加载训练好的代理，提供 predict: (M,98) 物理参数 → (M,3) 物理性能。"""

    def __init__(self, models=None, device=None, dataset_for_fallback=DATASET):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.target_keys = list(TARGET_KEYS)
        self.grid = GRID
        self.dataset_for_fallback = dataset_for_fallback
        self.tt_div = X_NORM['tt_div']
        self.rr_sub = X_NORM['rr_sub']
        self.rr_div = X_NORM['rr_div']

        # ---- 后端识别 ----
        # models 可为: None(用默认三 ckpt) / dict{target:path} / str(单 MIMO ckpt)
        if isinstance(models, str):
            self._init_mimo(models)
        else:
            self._init_multi(models)

    # ---------------- multi 后端：三个专属单输出网络 ----------------
    def _init_multi(self, models):
        self.mode = 'multi'
        ckpts = dict(DEFAULT_CKPTS)
        if isinstance(models, dict):
            ckpts.update(models)

        self.models = {}
        self.y_mean = np.zeros((1, 3), np.float32)
        self.y_std = np.ones((1, 3), np.float32)
        fallback_targets = []

        for i, target in enumerate(self.target_keys):
            path = find_file(ckpts[target])
            ck = torch.load(path, map_location=self.device, weights_only=False)

            if isinstance(ck, dict) and 'state_dict' in ck:
                arch = ck.get('arch', 'default')
                state = ck['state_dict']
                mean = ck.get('y_mean'); std = ck.get('y_std')
            else:                                   # 裸 state_dict（当前仓库的情形）
                arch = 'default'
                state = ck
                mean = std = None

            model = _build_model(arch, 1, target).to(self.device)
            model.load_state_dict(state)
            model.eval()
            self.models[target] = model

            if mean is not None and std is not None:
                self.y_mean[0, i] = float(np.asarray(mean).reshape(-1)[0])
                self.y_std[0, i] = float(np.asarray(std).reshape(-1)[0])
            else:
                m, s = self._fallback_stats(target)
                self.y_mean[0, i], self.y_std[0, i] = m, s
                fallback_targets.append(target)

        if fallback_targets:
            print(f'WARN: stats fallback —— 从 {self.dataset_for_fallback} 复算 '
                  f'{fallback_targets} 的 mean/std（split_seed={SPLIT_SEED}, '
                  f'val_split={VAL_SPLIT}）。建议重训时改用含 y_mean/y_std 的 checkpoint。')

    # ---------------- mimo 后端：单个三输出网络 ----------------
    def _init_mimo(self, ckpt_path):
        self.mode = 'mimo'
        path = find_file(ckpt_path)
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if not (isinstance(ck, dict) and 'state_dict' in ck):
            raise ValueError(
                f'{ckpt_path} 不是 MIMO checkpoint（应为含 state_dict/y_mean/y_std 的 dict）。'
                f'若要用三个专属网络，请不要传 --model（用默认）或传 dict。')

        self.target_keys = ck.get('target_keys', list(TARGET_KEYS))
        n_out = ck.get('n_outputs', len(self.target_keys))
        self.grid = ck.get('grid_size', GRID)
        arch = ck.get('arch', 'cnn')
        Model = ChiralMLP if arch == 'mlp' else ChiralCNN
        try:
            self.model = Model(n_outputs=n_out).to(self.device)
        except TypeError:
            self.model = Model().to(self.device)
        self.model.load_state_dict(ck['state_dict'])
        self.model.eval()

        if 'y_mean' in ck and 'y_std' in ck:
            self.y_mean = np.asarray(ck['y_mean'], np.float32).reshape(1, -1)
            self.y_std = np.asarray(ck['y_std'], np.float32).reshape(1, -1)
        else:
            ms = [self._fallback_stats(t) for t in self.target_keys]
            self.y_mean = np.array([[m for m, _ in ms]], np.float32)
            self.y_std = np.array([[s for _, s in ms]], np.float32)
            print('WARN: stats fallback —— MIMO checkpoint 缺 y_mean/y_std，已从数据集复算。')

        xn = ck.get('x_norm', X_NORM)
        self.tt_div, self.rr_sub, self.rr_div = xn['tt_div'], xn['rr_sub'], xn['rr_div']

    # ---------------- 输入构造 ----------------
    def _to_input(self, params_phys):
        """(M,98) 物理参数 → (M,2,7,7) 归一化张量（与 train_cnn.load_data 一致）。"""
        M, nc = params_phys.shape[0], self.grid * self.grid
        tt = params_phys[:, :nc].reshape(M, self.grid, self.grid) / self.tt_div
        rr = (params_phys[:, nc:].reshape(M, self.grid, self.grid) - self.rr_sub) / self.rr_div
        X = np.stack([tt, rr], axis=1).astype(np.float32)
        return torch.from_numpy(X).to(self.device)

    @torch.no_grad()
    def predict(self, params_phys):
        """(M,98) → (M,3) 物理量，列顺序 = target_keys。向量化，一次吃整代种群。"""
        params_phys = np.atleast_2d(np.asarray(params_phys, np.float32))
        X = self._to_input(params_phys)
        if self.mode == 'mimo':
            out = self.model(X).cpu().numpy()                    # (M,3) 标准化
        else:
            cols = []
            for target in self.target_keys:
                o = self.models[target](X).cpu().numpy().reshape(-1, 1)  # (M,1)
                cols.append(o)
            out = np.concatenate(cols, axis=1)                   # (M,3) 标准化
        return out * self.y_std + self.y_mean                    # 反标准化 → 物理量

    def reachable_envelope(self, n=20000, seed=0):
        """随机采样（壁厚二值 + 半径连续）估计各目标可达范围 (3,2)=[min,max]。

        用于反向设计前判断目标是否落在当前结构 + 代理可达域内。
        """
        rng = np.random.default_rng(seed)
        tt = rng.choice(TT_SET, size=(n, N_CELLS)).astype(np.float32)
        rr = rng.uniform(RR_LO, RR_HI, size=(n, N_CELLS)).astype(np.float32)
        params = np.concatenate([tt, rr], axis=1)
        pred = self.predict(params)
        return np.stack([pred.min(axis=0), pred.max(axis=0)], axis=1)  # (3,2)

    # ---------------- 反标准化统计量兜底 ----------------
    def _fallback_stats(self, target):
        """用与训练相同 split_seed/val_split 复算单目标 (mean, std)。

        180° 旋转增强只复制样本、不改变 mean/std，故无需重现增强。
        """
        path = find_file(self.dataset_for_fallback)
        _, y = load_data(path, target=target)
        n_val = int(len(y) * VAL_SPLIT)
        idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(SPLIT_SEED))
        y_train = y[idx[n_val:]]
        _, _, mean, std = normalize(y_train, y_train[:1])
        return float(mean.item()), float(std.item())
