"""Day 32: 控制变量消融实验实录（损失函数 + SE 通道注意力模块 + 残差热力图）.

设计原则（对齐 Day 31 可复现消融规范）：
- 固定数据集（场景级隔离：8 景训练、4 景独立测试，128x128x31，4x 下采样）
- 固定优化器（AdamW + Warmup + Cosine）、总步数预算、Batch Size 与评估口径
- 全部 5 组消融变体均跑 3 个随机种子（42 / 1024 / 2026），汇报 mean ± std
- 同步记录 Params / 单图推理耗时，并使用 hsi_vis.py 导出共享色阶残差热力图与光谱曲线

变体清单：
- M0 (Baseline):        FusionNet (无 SE) + Charbonnier
- M1 (+SpecGrad):       FusionNet (无 SE) + Charbonnier + λ_spec * L_spec_grad
- M2 (+CosSAM):         FusionNet (无 SE) + Charbonnier + λ_spec * L_spec_grad + λ_sam * L_cos_sam
- M3 (+SE-Attn):        FusionNet (有 SE) + Charbonnier + λ_spec * L_spec_grad + λ_sam * L_cos_sam
- M4 (+SpatGrad+DC):    FusionNet (有 SE) + 全套联合损失（+ L_spat_grad + L_dc）
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsi_vis import (
    compute_residual_map,
    compute_stretch_bounds,
    draw_rgb_with_zoom,
    make_false_color,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =====================================================================
# 1. 物理退化与多场景合成数据集（场景级隔离，杜绝空间泄漏）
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
    """构造含多种地物端元、锐利几何边界与细密纹理的高光谱场景（无随机噪声泄漏）."""
    wl = torch.linspace(0.0, 1.0, B)
    # 5 条差异明显的物理反射率端元曲线（植被红边、水体/暗目标、土壤、建筑屋顶、窄吸收峰矿物）
    endmembers = torch.stack(
        [
            0.08 + 0.72 / (1.0 + torch.exp(-18.0 * (wl - 0.52))),
            0.42 * torch.exp(-3.0 * wl) + 0.05,
            0.16 + 0.52 * wl + 0.08 * torch.sin(3.0 * math.pi * wl),
            0.25 + 0.42 * torch.exp(-((wl - 0.27) / 0.12) ** 2) + 0.34 * torch.exp(-((wl - 0.79) / 0.10) ** 2),
            0.20 + 0.35 * torch.exp(-((wl - 0.48) / 0.06) ** 2) + 0.28 * torch.exp(-((wl - 0.68) / 0.07) ** 2),
        ],
        dim=0,
    ).clamp(0.04, 0.96)

    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    phase = 0.65 * seed_idx
    cx = 0.28 + 0.44 * (((seed_idx * 37) % 11) / 10.0)
    cy = 0.28 + 0.44 * (((seed_idx * 53) % 11) / 10.0)

    # 锐利矩形建筑块 + 圆形水池/目标 + 高频斜向条纹 + 窄带斑块
    rect = ((xx - cx).abs() < (0.14 + 0.05 * (seed_idx % 3))) & ((yy - cy).abs() < (0.12 + 0.04 * (seed_idx % 2)))
    circle = ((xx - (1.0 - cx)) ** 2 + (yy - (1.0 - cy)) ** 2) < (0.028 + 0.012 * (seed_idx % 3))
    stripes = (torch.sin(2.0 * math.pi * (4.0 + seed_idx % 3) * xx + phase)
               * torch.cos(2.0 * math.pi * (3.0 + (seed_idx + 1) % 3) * yy)) > 0.28
    # 细窄目标（容易在仅像素损失下发生光谱串色）
    thin_bar = (((xx - 0.5) * math.cos(0.4 + 0.3 * seed_idx) + (yy - 0.5) * math.sin(0.4 + 0.3 * seed_idx)).abs() < 0.035)

    abund = torch.zeros(5, H, W)
    abund[0] = 0.50 + 0.16 * torch.sin(5.0 * xx + phase) * torch.cos(3.0 * yy)
    abund[1] = rect.float() * 0.88
    abund[2] = circle.float() * 0.85
    abund[3] = stripes.float() * 0.72
    abund[4] = thin_bar.float() * 0.90
    abund = abund / (abund.sum(dim=0, keepdim=True) + 1e-6)

    cube = torch.einsum("kb,khw->bhw", endmembers, abund).clamp(0.02, 0.98)
    return cube


# =====================================================================
# 2. 模型定义：残差基线 vs +SE 通道注意力模块
# =====================================================================
class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力：按全局光谱统计量自适应重标定通道权重."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, channels: int, use_se: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.se = SEBlock(channels) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv2(self.act(self.conv1(x)))
        h = self.se(h)
        return x + h


class FusionResNet(nn.Module):
    """轻量双输入残差融合网络（预测相对 Bicubic 上采样 LR-HSI 的高频与光谱残差）."""

    def __init__(self, B: int = 31, b: int = 4, hidden: int = 48, n_blocks: int = 4, use_se: bool = False) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(B + b, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*[ResBlock(hidden, use_se=use_se) for _ in range(n_blocks)])
        self.tail = nn.Conv2d(hidden, B, kernel_size=3, padding=1)

    def forward(self, y_up: torch.Tensor, x_msi: torch.Tensor) -> torch.Tensor:
        feat = self.head(torch.cat([y_up, x_msi], dim=1))
        feat = self.body(feat)
        return y_up + self.tail(feat)


# =====================================================================
# 3. 损失函数与评价指标
# =====================================================================
def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))


def spectral_grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dl_p = pred[:, 1:, :, :] - pred[:, :-1, :, :]
    dl_t = target[:, 1:, :, :] - target[:, :-1, :, :]
    return F.l1_loss(dl_p, dl_t)


def spatial_grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))


def cosine_sam_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """稳定版余弦光谱损失: 1 - cos(theta)，规避 acos 在 cos->1 处的梯度爆炸."""
    dot = (pred * target).sum(dim=1)
    norm_p = torch.sqrt((pred * pred).sum(dim=1) + eps)
    norm_t = torch.sqrt((target * target).sum(dim=1) + eps)
    cos_sim = (dot / (norm_p * norm_t)).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.mean(1.0 - cos_sim)


@torch.no_grad()
def compute_ssim_mean(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """简明逐波段 SSIM（窗口 7x7 均值滤波近似，统一口径用于内部消融对比）."""
    c1, c2 = 0.01**2, 0.03**2
    k = torch.ones((pred.shape[1], 1, 7, 7), device=pred.device, dtype=pred.dtype) / 49.0
    p_pad = F.pad(pred, (3, 3, 3, 3), mode="reflect")
    g_pad = F.pad(gt, (3, 3, 3, 3), mode="reflect")
    mu_p = F.conv2d(p_pad, k, groups=pred.shape[1])
    mu_g = F.conv2d(g_pad, k, groups=gt.shape[1])
    sig_p = F.conv2d(p_pad * p_pad, k, groups=pred.shape[1]) - mu_p * mu_p
    sig_g = F.conv2d(g_pad * g_pad, k, groups=gt.shape[1]) - mu_g * mu_g
    sig_pg = F.conv2d(p_pad * g_pad, k, groups=pred.shape[1]) - mu_p * mu_g
    ssim_map = ((2 * mu_p * mu_g + c1) * (2 * sig_pg + c2)) / ((mu_p * mu_p + mu_g * mu_g + c1) * (sig_p + sig_g + c2))
    return ssim_map.mean().item()


@torch.no_grad()
def evaluate_metrics(pred: torch.Tensor, gt: torch.Tensor, ratio: int = 4) -> dict[str, float]:
    p = pred.clamp(0.0, 1.0)
    mse_b = ((p - gt) ** 2).mean(dim=(0, 2, 3)).clamp(min=1e-12)
    mpsnr = (10.0 * torch.log10(1.0 / mse_b)).mean().item()
    mssim = compute_ssim_mean(p, gt)

    dot = (p * gt).sum(dim=1)
    cos = (dot / (torch.linalg.norm(p, dim=1).clamp(min=1e-8) * torch.linalg.norm(gt, dim=1).clamp(min=1e-8))).clamp(
        -1.0 + 1e-7, 1.0 - 1e-7
    )
    sam = (torch.acos(cos) * (180.0 / math.pi)).mean().item()
    mean_b = gt.mean(dim=(0, 2, 3)).clamp(min=1e-4)
    ergas = (100.0 / ratio) * torch.sqrt((mse_b / (mean_b**2)).mean()).item()
    return {"mPSNR": mpsnr, "mSSIM": mssim, "SAM": sam, "ERGAS": ergas}


# =====================================================================
# 4. 消融配置与单次训练函数
# =====================================================================
@dataclass(frozen=True)
class VariantConfig:
    id: str
    label: str
    use_se: bool
    w_spec: float
    w_sam: float
    w_spat: float
    w_dc: float


VARIANTS = [
    VariantConfig("M0", "Baseline (Charb)", use_se=False, w_spec=0.0, w_sam=0.0, w_spat=0.0, w_dc=0.0),
    VariantConfig("M1", "+ SpecGrad", use_se=False, w_spec=0.25, w_sam=0.0, w_spat=0.0, w_dc=0.0),
    VariantConfig("M2", "+ CosSAM", use_se=False, w_spec=0.25, w_sam=0.50, w_spat=0.0, w_dc=0.0),
    VariantConfig("M3", "+ SE-Attn", use_se=True, w_spec=0.25, w_sam=0.50, w_spat=0.0, w_dc=0.0),
    VariantConfig("M4", "+ SpatGrad + DC", use_se=True, w_spec=0.25, w_sam=0.50, w_spat=0.15, w_dc=0.15),
]


def lr_factor(step: int, total_steps: int, warmup_steps: int = 15) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.05 + 0.475 * (1.0 + math.cos(math.pi * progress))


def run_one_seed(
    cfg: VariantConfig,
    seed: int,
    train_gt: torch.Tensor,
    train_yup: torch.Tensor,
    train_y: torch.Tensor,
    train_x: torch.Tensor,
    test_gt: torch.Tensor,
    test_yup: torch.Tensor,
    test_x: torch.Tensor,
    psf: torch.Tensor,
    R: torch.Tensor,
    device: torch.device,
    steps: int = 240,
    ratio: int = 4,
) -> tuple[dict[str, float], float, int, torch.Tensor]:
    seed_everything(seed)
    model = FusionResNet(B=train_gt.shape[1], b=train_x.shape[1], hidden=48, n_blocks=4, use_se=cfg.use_se).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)

    for step in range(steps):
        factor = lr_factor(step, steps, warmup_steps=15)
        for pg in opt.param_groups:
            pg["lr"] = 2.5e-3 * factor

        model.train()
        # 每次随机采样 4 个训练场景，保持所有变体采样序列完全一致
        idx = torch.randint(0, train_gt.shape[0], (4,), device=device)
        pred = model(train_yup[idx], train_x[idx])
        gt_b = train_gt[idx]

        loss = charbonnier_loss(pred, gt_b)
        if cfg.w_spec > 0:
            loss = loss + cfg.w_spec * spectral_grad_loss(pred, gt_b)
        if cfg.w_sam > 0:
            loss = loss + cfg.w_sam * cosine_sam_loss(pred, gt_b)
        if cfg.w_spat > 0:
            loss = loss + cfg.w_spat * spatial_grad_loss(pred, gt_b)
        if cfg.w_dc > 0:
            y_hat = degrade_spatial(pred, psf, ratio=ratio)
            x_hat = degrade_spectral(pred, R)
            loss = loss + cfg.w_dc * (F.l1_loss(y_hat, train_y[idx]) + F.l1_loss(x_hat, train_x[idx]))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        pred_test = model(test_yup, test_x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0 / test_gt.shape[0]
    metrics = evaluate_metrics(pred_test, test_gt, ratio=ratio)
    return metrics, latency_ms, n_params, pred_test.detach().cpu()


# =====================================================================
# 5. 科研级残差热力图 + RGB 局部放大 + 光谱误差曲线可视化
# =====================================================================
def save_ablation_figure(
    gt_scene: np.ndarray,
    preds_map: dict[str, np.ndarray],
    save_path: Path,
) -> None:
    bands = (24, 14, 5)
    bounds = compute_stretch_bounds(gt_scene, bands)
    roi = (36, 40, 36, 36)
    py, px = 54, 62  # 位于细窄目标与边界交互区

    keys = ["M0", "M2", "M3", "M4"]
    titles = {
        "M0": "M0: Baseline (Charb)",
        "M2": "M2: + SpecGrad + CosSAM",
        "M3": "M3: + SE-Attn",
        "M4": "M4: Full (+ SpatGrad + DC)",
    }
    residuals = {k: compute_residual_map(gt_scene, preds_map[k], mode="mae") for k in keys}
    shared_vmax = max(float(np.percentile(r, 99.0)) for r in residuals.values())
    shared_vmax = max(shared_vmax, 1e-3)

    fig = plt.figure(figsize=(14.5, 9.2), dpi=160)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1.0, 0.92], hspace=0.28, wspace=0.14)

    # 第 1 行：伪彩色 + ROI 局部放大
    for i, k in enumerate(keys):
        ax = fig.add_subplot(gs[0, i])
        rgb = make_false_color(preds_map[k], bands, bounds=bounds)
        draw_rgb_with_zoom(ax, rgb, roi, titles[k])

    # 第 2 行：共享色阶残差热力图（shared_vmax）
    im = None
    for i, k in enumerate(keys):
        ax = fig.add_subplot(gs[1, i])
        im = ax.imshow(residuals[k], cmap="inferno", vmin=0.0, vmax=shared_vmax)
        mean_err = float(residuals[k].mean())
        ax.set_title(f"{k} Residual (MAE={mean_err:.4f})", fontsize=9.5, fontweight="bold")
        ax.axis("off")
    cbar_ax = fig.add_axes([0.925, 0.40, 0.012, 0.24])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Shared MAE", fontsize=9)

    # 第 3 行左侧：单像素光谱反射率对比
    wl = np.linspace(400, 700, gt_scene.shape[-1])
    colors = {"M0": "#94a3b8", "M2": "#f59e0b", "M3": "#06b6d4", "M4": "#4f46e5"}
    ax_spec = fig.add_subplot(gs[2, :2])
    ax_spec.plot(wl, gt_scene[py, px, :], color="#0f172a", lw=2.2, label="GT Reference")
    for k in keys:
        ax_spec.plot(wl, preds_map[k][py, px, :], color=colors[k], lw=1.5, ls="--" if k != "M4" else "-", label=k)
    ax_spec.set_title(f"Spectral Signature at Boundary Pixel (y={py}, x={px})", fontsize=10, fontweight="bold")
    ax_spec.set_xlabel("Wavelength (nm)")
    ax_spec.set_ylabel("Reflectance")
    ax_spec.grid(True, alpha=0.25)
    ax_spec.legend(ncol=5, fontsize=8, loc="upper left")

    # 第 3 行右侧：各波段绝对光谱误差曲线
    ax_err = fig.add_subplot(gs[2, 2:])
    for k in keys:
        band_mae = np.mean(np.abs(preds_map[k] - gt_scene), axis=(0, 1))
        ax_err.plot(wl, band_mae, color=colors[k], lw=1.8, label=k)
    ax_err.set_title("Per-Band Mean Absolute Error Across Full Scene", fontsize=10, fontweight="bold")
    ax_err.set_xlabel("Wavelength (nm)")
    ax_err.set_ylabel("Band MAE")
    ax_err.grid(True, alpha=0.25)
    ax_err.legend(ncol=4, fontsize=8, loc="upper right")

    fig.suptitle("Day 32 Controlled Ablation: Loss Terms & SE Channel Attention (Seed 42, Test Scene 0)", fontsize=12.5, fontweight="bold", y=0.98)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 1024, 2026]
    ratio = 4
    H, W, B, b = 128, 128, 31, 4

    psf = make_gaussian_psf(ksize=7, sigma=1.2).to(device)
    R = make_srf(B=B, b=b).to(device)

    train_gt = torch.stack([build_hsi_scene(H, W, B=B, seed_idx=i) for i in range(8)], dim=0).to(device)
    test_gt = torch.stack([build_hsi_scene(H, W, B=B, seed_idx=100 + i) for i in range(4)], dim=0).to(device)

    train_y = degrade_spatial(train_gt, psf, ratio=ratio)
    train_x = degrade_spectral(train_gt, R)
    train_yup = F.interpolate(train_y, size=(H, W), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

    test_y = degrade_spatial(test_gt, psf, ratio=ratio)
    test_x = degrade_spectral(test_gt, R)
    test_yup = F.interpolate(test_y, size=(H, W), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

    print(f"Device: {device} | Train: {tuple(train_gt.shape)} | Test: {tuple(test_gt.shape)} | Seeds: {seeds}")
    bic_metrics = evaluate_metrics(test_yup, test_gt, ratio=ratio)
    print(f"Bicubic | mPSNR={bic_metrics['mPSNR']:.2f} | mSSIM={bic_metrics['mSSIM']:.4f} | SAM={bic_metrics['SAM']:.4f} | ERGAS={bic_metrics['ERGAS']:.4f}")

    summary = {"device": str(device), "seeds": seeds, "bicubic": bic_metrics, "variants": {}}
    preds_seed42: dict[str, np.ndarray] = {}

    for cfg in VARIANTS:
        rows = []
        latencies = []
        n_params = 0
        for sd in seeds:
            m, lat, n_params, pred_cpu = run_one_seed(
                cfg, sd, train_gt, train_yup, train_y, train_x, test_gt, test_yup, test_x, psf, R, device
            )
            rows.append(m)
            latencies.append(lat)
            if sd == 42:
                preds_seed42[cfg.id] = pred_cpu[0].permute(1, 2, 0).clamp(0.0, 1.0).numpy()

        stats = {}
        for k in ["mPSNR", "mSSIM", "SAM", "ERGAS"]:
            vals = [r[k] for r in rows]
            stats[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        lat_mean = float(np.mean(latencies))
        summary["variants"][cfg.id] = {
            "label": cfg.label,
            "params": int(n_params),
            "latency_ms": lat_mean,
            "metrics": stats,
        }
        print(
            f"{cfg.id} ({cfg.label:<16}) | Params={n_params/1000:5.1f}K | {lat_mean:5.2f} ms/img | "
            f"mPSNR={stats['mPSNR']['mean']:.2f}±{stats['mPSNR']['std']:.2f} | "
            f"mSSIM={stats['mSSIM']['mean']:.4f}±{stats['mSSIM']['std']:.4f} | "
            f"SAM={stats['SAM']['mean']:.4f}±{stats['SAM']['std']:.4f} | "
            f"ERGAS={stats['ERGAS']['mean']:.4f}±{stats['ERGAS']['std']:.4f}"
        )

    gt_np = test_gt[0].detach().cpu().permute(1, 2, 0).numpy()
    fig_path = Path("hsi_msi_fusion/assets/2026-12-29_day32_ablation_heatmap.png")
    save_ablation_figure(gt_np, preds_seed42, fig_path)
    print(f"Saved figure to: {fig_path}")

    out_json = Path("output/day32_ablation_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON summary to: {out_json}")


if __name__ == "__main__":
    main()
