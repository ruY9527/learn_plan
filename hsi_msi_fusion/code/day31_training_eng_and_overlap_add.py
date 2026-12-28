"""Day 31: 训练工程、EMA 平滑、Overlap-Add 无缝切块推理与多种子方差验证脚本.

验证三项核心机制：
1. 实验 A：Constant LR vs StepLR vs Warmup+Cosine vs Warmup+Cosine+EMA 的收敛精度与尾部抖动；
2. 实验 B：128x128 大图切块推理对比（全图参考 vs 硬切块 vs 50%均值重叠 vs 2D Hann 窗 Overlap-Add），
          量化拼接缝处的像素跳变误差（Seam Jump Error）；
3. 实验 C：3 个随机种子（42 / 1024 / 2026）重复训练的 mean ± std，量化“单种子伪涨点”风险。
"""

from __future__ import annotations

import copy
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================================
# 1. 物理退化与数据构造
# =====================================================================
def make_gaussian_psf(ksize: int = 7, sigma: float = 1.2) -> torch.Tensor:
    ax = torch.arange(ksize, dtype=torch.float32) - ksize // 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    k = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    return k / k.sum()


def make_srf(B: int = 31, b: int = 4) -> torch.Tensor:
    wl = torch.linspace(0.0, 1.0, B)
    centers = torch.linspace(0.15, 0.85, b)
    R = torch.stack([torch.exp(-((wl - c) / 0.16) ** 2) for c in centers], dim=0)
    return R / R.sum(dim=1, keepdim=True)


def degrade_spatial(z: torch.Tensor, psf: torch.Tensor, ratio: int = 4) -> torch.Tensor:
    B = z.shape[1]
    pad = psf.shape[0] // 2
    w = psf.view(1, 1, psf.shape[0], psf.shape[1]).repeat(B, 1, 1, 1)
    return F.conv2d(F.pad(z, (pad, pad, pad, pad), mode="reflect"), w, groups=B)[:, :, ::ratio, ::ratio]


def degrade_spectral(z: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    return torch.einsum("cb,nbhw->nchw", R, z)


def build_hsi_scene(H: int, W: int, B: int = 31, seed_idx: int = 0) -> torch.Tensor:
    wl = torch.linspace(0.0, 1.0, B)
    endmembers = torch.stack(
        [
            0.12 + 0.65 / (1.0 + torch.exp(-16.0 * (wl - 0.52))),
            0.45 * torch.exp(-2.8 * wl) + 0.06,
            0.18 + 0.50 * wl,
            0.22 + 0.45 * torch.exp(-((wl - 0.28) / 0.14) ** 2) + 0.30 * torch.exp(-((wl - 0.78) / 0.12) ** 2),
        ],
        dim=0,
    ).clamp(0.05, 0.95)

    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    cx = 0.25 + 0.5 * (((seed_idx * 37) % 10) / 10.0)
    cy = 0.25 + 0.5 * (((seed_idx * 53) % 10) / 10.0)
    m1 = ((xx - cx).abs() < 0.22) & ((yy - cy).abs() < 0.18)
    m2 = ((xx - (1 - cx)) ** 2 + (yy - (1 - cy)) ** 2) < 0.045
    m3 = (torch.sin(2.0 * math.pi * (3 + seed_idx % 3) * xx) * torch.cos(2.0 * math.pi * (2 + seed_idx % 2) * yy)) > 0.30

    abund = torch.zeros(4, H, W)
    abund[0] = 0.55 + 0.18 * torch.sin(4.0 * xx + seed_idx)
    abund[1] = m1.float() * 0.85
    abund[2] = m2.float() * 0.80
    abund[3] = m3.float() * 0.70
    abund = abund / (abund.sum(dim=0, keepdim=True) + 1e-6)
    return torch.einsum("kb,khw->bhw", endmembers, abund).clamp(0.02, 0.98)


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))


@torch.no_grad()
def eval_metrics(pred: torch.Tensor, gt: torch.Tensor, ratio: int = 4) -> dict[str, float]:
    p = pred.clamp(0.0, 1.0)
    mse_b = ((p - gt) ** 2).mean(dim=(0, 2, 3)).clamp(min=1e-12)
    mpsnr = (10.0 * torch.log10(1.0 / mse_b)).mean().item()
    dot = (p * gt).sum(dim=1)
    cos = (dot / (torch.linalg.norm(p, dim=1).clamp(min=1e-8) * torch.linalg.norm(gt, dim=1).clamp(min=1e-8))).clamp(
        -1.0 + 1e-7, 1.0 - 1e-7
    )
    sam = (torch.acos(cos) * (180.0 / math.pi)).mean().item()
    mean_b = gt.mean(dim=(0, 2, 3)).clamp(min=1e-4)
    ergas = (100.0 / ratio) * torch.sqrt((mse_b / (mean_b**2)).mean()).item()
    return {"mPSNR": mpsnr, "SAM": sam, "ERGAS": ergas}


# =====================================================================
# 2. 融合网络与 EMA / Warmup+Cosine 工具
# =====================================================================
class FusionNet(nn.Module):
    """5 层零填充残差卷积网络（感受野 11x11，切块边界会产生真实零填充偏移）."""

    def __init__(self, B: int = 31, b: int = 4, hidden: int = 40) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(B + b, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, B, 3, padding=1),
        )

    def forward(self, y_lr: torch.Tensor, x_msi: torch.Tensor) -> torch.Tensor:
        y_up = F.interpolate(y_lr, size=x_msi.shape[-2:], mode="bilinear", align_corners=False)
        return y_up + self.net(torch.cat([y_up, x_msi], dim=1))


class ModelEMA:
    """轻量 EMA 权重平滑器（含早期 warmup 动态衰减保护）."""

    def __init__(self, model: nn.Module, decay: float = 0.985) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        # 早期步数动态降低 decay，避免被随机初始化权重长期拖累
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.02
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# =====================================================================
# 3. 大图切块重叠推理（Hard Tiling vs Uniform Overlap vs 2D Hann OLA）
# =====================================================================
def make_2d_window(patch_size: int, mode: str = "hann") -> torch.Tensor:
    if mode == "uniform":
        return torch.ones((1, 1, patch_size, patch_size), dtype=torch.float32)
    # 2D Hann 窗（加 1e-3 底噪防止最外圈边角像素除零）
    w1d = torch.hann_window(patch_size, periodic=False) + 1e-3
    w2d = torch.outer(w1d, w1d)
    return w2d.view(1, 1, patch_size, patch_size)


@torch.no_grad()
def tiled_inference(
    model: nn.Module,
    y_lr: torch.Tensor,
    x_msi: torch.Tensor,
    ratio: int = 4,
    patch_size: int = 32,
    stride: int = 16,
    window_mode: str = "hann",
) -> torch.Tensor:
    N, B, h_lr, w_lr = y_lr.shape
    H, W = x_msi.shape[-2:]
    assert patch_size % ratio == 0 and stride % ratio == 0
    out = torch.zeros((N, B, H, W), dtype=y_lr.dtype)
    weight_acc = torch.zeros((1, 1, H, W), dtype=y_lr.dtype)
    win = make_2d_window(patch_size, mode=window_mode)

    ys = list(range(0, H - patch_size + 1, stride))
    if ys[-1] != H - patch_size:
        ys.append(H - patch_size)
    xs = list(range(0, W - patch_size + 1, stride))
    if xs[-1] != W - patch_size:
        xs.append(W - patch_size)

    for top in ys:
        for left in xs:
            y_patch = y_lr[:, :, top // ratio : (top + patch_size) // ratio, left // ratio : (left + patch_size) // ratio]
            x_patch = x_msi[:, :, top : top + patch_size, left : left + patch_size]
            pred_patch = model(y_patch, x_patch)
            out[:, :, top : top + patch_size, left : left + patch_size] += pred_patch * win
            weight_acc[:, :, top : top + patch_size, left : left + patch_size] += win

    return out / weight_acc.clamp(min=1e-8)


@torch.no_grad()
def compute_seam_jump_error(pred: torch.Tensor, gt: torch.Tensor, tile_step: int = 32) -> float:
    """衡量切块接缝处（x/y = 32, 64, 96）相邻像素跨界跳变与 GT 真实梯度的绝对偏差."""
    H, W = gt.shape[-2:]
    diffs = []
    for pos in range(tile_step, H, tile_step):
        pred_jump_y = (pred[:, :, pos, :] - pred[:, :, pos - 1, :]).abs()
        gt_jump_y = (gt[:, :, pos, :] - gt[:, :, pos - 1, :]).abs()
        diffs.append((pred_jump_y - gt_jump_y).abs().mean().item())
    for pos in range(tile_step, W, tile_step):
        pred_jump_x = (pred[:, :, :, pos] - pred[:, :, :, pos - 1]).abs()
        gt_jump_x = (gt[:, :, :, pos] - gt[:, :, :, pos - 1]).abs()
        diffs.append((pred_jump_x - gt_jump_x).abs().mean().item())
    return float(np.mean(diffs))


# =====================================================================
# 4. 运行三大实验
# =====================================================================
def train_model(
    train_gt: torch.Tensor,
    test_gt: torch.Tensor,
    psf: torch.Tensor,
    R: torch.Tensor,
    mode: str,
    seed: int = 42,
    steps: int = 240,
) -> tuple[nn.Module, dict[str, float], float]:
    seed_everything(seed)
    train_y, train_x = degrade_spatial(train_gt, psf, 4), degrade_spectral(train_gt, R)
    test_y, test_x = degrade_spatial(test_gt, psf, 4), degrade_spectral(test_gt, R)

    model = FusionNet(B=31, b=4, hidden=40)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    ema = ModelEMA(model, decay=0.96) if "ema" in mode else None

    if mode == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=80, gamma=0.5)
    elif mode in ("cosine", "cosine_ema"):
        sched = build_warmup_cosine_scheduler(opt, total_steps=steps, warmup_steps=20, min_lr_ratio=0.02)
    else:
        sched = None

    tail_psnrs: list[float] = []
    # Mini-batch SGD/Adam（每次采 2 景）制造真实随机梯度噪声，凸显调度器与 EMA 效果
    n_train = train_gt.shape[0]
    for s in range(steps):
        idx = torch.randperm(n_train)[:2]
        opt.zero_grad()
        pred = model(train_y[idx], train_x[idx])
        loss = charbonnier_loss(pred, train_gt[idx], eps=1e-3)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        if sched is not None:
            sched.step()
        if ema is not None:
            ema.update(model)

        if s >= steps - 40 and (s + 1) % 8 == 0:
            eval_net = ema.ema if ema is not None else model
            eval_net.eval()
            with torch.no_grad():
                m = eval_metrics(eval_net(test_y, test_x), test_gt, ratio=4)
            tail_psnrs.append(m["mPSNR"])
            model.train()

    final_net = ema.ema if ema is not None else model
    final_net.eval()
    with torch.no_grad():
        final_m = eval_metrics(final_net(test_y, test_x), test_gt, ratio=4)
    tail_std = float(np.std(tail_psnrs))
    return final_net, final_m, tail_std


def main() -> None:
    psf = make_gaussian_psf(ksize=7, sigma=1.2)
    R = make_srf(B=31, b=4)

    scenes = torch.stack([build_hsi_scene(32, 32, 31, seed_idx=i) for i in range(8)], dim=0)
    train_gt, test_gt = scenes[:6], scenes[6:]

    print("=" * 84)
    print("实验 A：学习率调度与 EMA 权重平滑对比（Mini-batch=2, 240 步, Seed=42）")
    print("=" * 84)
    print(f"{'训练配置':<28} | {'mPSNR (dB) ↑':>12} | {'SAM (deg) ↓':>11} | {'ERGAS ↓':>8} | {'尾部 PSNR 抖动(std) ↓':>20}")
    print("-" * 84)

    trained_best = None
    for label, mode in [
        ("1. Constant LR (无调度)", "const"),
        ("2. StepLR (每 80 步 ×0.5)", "step"),
        ("3. Warmup + Cosine", "cosine"),
        ("4. Warmup + Cosine + EMA", "cosine_ema"),
    ]:
        net, m, tail_std = train_model(train_gt, test_gt, psf, R, mode=mode, seed=42, steps=240)
        print(f"{label:<28} | {m['mPSNR']:12.2f} | {m['SAM']:11.3f} | {m['ERGAS']:8.3f} | {tail_std:20.4f}")
        if mode == "cosine_ema":
            trained_best = net

    print("\n" + "=" * 86)
    print("实验 B：128×128×31 大图切块推理拼接缝对比（patch=32，量化 Seam Jump Error）")
    print("=" * 86)
    big_gt = build_hsi_scene(128, 128, 31, seed_idx=9).unsqueeze(0)
    big_y, big_x = degrade_spatial(big_gt, psf, 4), degrade_spectral(big_gt, R)

    assert trained_best is not None
    trained_best.eval()
    with torch.no_grad():
        pred_full = trained_best(big_y, big_x)
        pred_hard = tiled_inference(trained_best, big_y, big_x, 4, patch_size=32, stride=32, window_mode="uniform")
        pred_unif = tiled_inference(trained_best, big_y, big_x, 4, patch_size=32, stride=16, window_mode="uniform")
        pred_hann = tiled_inference(trained_best, big_y, big_x, 4, patch_size=32, stride=16, window_mode="hann")

    print(f"{'推理切块策略':<30} | {'mPSNR (dB) ↑':>12} | {'SAM (deg) ↓':>11} | {'接缝跳变误差 SeamMAE ↓':>22}")
    print("-" * 86)
    for name, pred in [
        ("1. Full-Image (无切块参考)", pred_full),
        ("2. Hard Tiling (stride=32, 0%)", pred_hard),
        ("3. Uniform Overlap (stride=16)", pred_unif),
        ("4. 2D Hann OLA (stride=16, 推荐)", pred_hann),
    ]:
        m = eval_metrics(pred, big_gt, ratio=4)
        seam_err = compute_seam_jump_error(pred.clamp(0.0, 1.0), big_gt, tile_step=32)
        print(f"{name:<30} | {m['mPSNR']:12.2f} | {m['SAM']:11.3f} | {seam_err:22.6f}")

    print("\n" + "=" * 74)
    print("实验 C：3 个随机种子（42 / 1024 / 2026）重复实验均值与标准差（防伪消融）")
    print("=" * 74)
    seeds = [42, 1024, 2026]
    psnr_list, sam_list, ergas_list = [], [], []
    for sd in seeds:
        _, m, _ = train_model(train_gt, test_gt, psf, R, mode="cosine_ema", seed=sd, steps=240)
        psnr_list.append(m["mPSNR"])
        sam_list.append(m["SAM"])
        ergas_list.append(m["ERGAS"])
        print(f"Seed {sd:<4} -> mPSNR: {m['mPSNR']:.2f} dB | SAM: {m['SAM']:.3f} deg | ERGAS: {m['ERGAS']:.3f}")

    print("-" * 74)
    print(
        f"3-Seed 统计 -> mPSNR: {np.mean(psnr_list):.2f} ± {np.std(psnr_list):.2f} dB | "
        f"SAM: {np.mean(sam_list):.3f} ± {np.std(sam_list):.3f} deg | "
        f"ERGAS: {np.mean(ergas_list):.3f} ± {np.std(ergas_list):.3f}"
    )


if __name__ == "__main__":
    main()
