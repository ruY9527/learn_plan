"""Day 30: HSI-MSI 融合损失函数机制验证与梯度平衡诊断脚本.

验证三项核心机制：
1. 实验 A：raw acos SAM vs clamped acos SAM vs (1 - cos) 光谱损失的梯度数值稳定性；
2. 实验 B：7 类损失项在相同输入残差下的 Loss 量级、梯度 L2 范数与 FFT norm="backward" vs "ortho" 缩放陷阱；
3. 实验 C：固定种子与轻量融合网络下，不同损失组合的 mPSNR / SAM / ERGAS / 高频梯度误差消融对比。
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)


# =====================================================================
# 1. 核心损失函数模块化实现
# =====================================================================
def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))


def cosine_sam_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """平滑余弦光谱损失: 1 - cos(theta), 彻底规避 acos 在 cos->1 处的梯度爆炸."""
    # pred, target: [N, B, H, W]
    dot = (pred * target).sum(dim=1)
    norm_p = torch.sqrt((pred * pred).sum(dim=1) + eps)
    norm_t = torch.sqrt((target * target).sum(dim=1) + eps)
    cos_sim = dot / (norm_p * norm_t)
    return torch.mean(1.0 - cos_sim)


def spatial_spectral_grad_loss(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """一阶空间梯度损失 + 一阶光谱差分损失."""
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    l_spat = 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))

    dl_p = pred[:, 1:, :, :] - pred[:, :-1, :, :]
    dl_t = target[:, 1:, :, :] - target[:, :-1, :, :]
    l_spec = F.l1_loss(dl_p, dl_t)
    return l_spat, l_spec


def fft_frequency_loss(pred: torch.Tensor, target: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    """2D 频域实数 FFT L1 损失（强制推荐使用 norm='ortho' 保持 Parseval 能量守恒）."""
    fp = torch.fft.rfft2(pred, norm=norm)
    ft = torch.fft.rfft2(target, norm=norm)
    # 使用实部与虚部拼接的 L1，避免复数模长在 0 点不可导
    diff_real = torch.abs(fp.real - ft.real)
    diff_imag = torch.abs(fp.imag - ft.imag)
    return torch.mean(diff_real + diff_imag)


# =====================================================================
# 2. 物理退化算子与标准评价指标
# =====================================================================
def make_gaussian_psf(ksize: int = 7, sigma: float = 1.2) -> torch.Tensor:
    ax = torch.arange(ksize, dtype=torch.float32) - ksize // 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    k = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    k = k / k.sum()
    return k


def make_srf(B: int = 31, b: int = 4) -> torch.Tensor:
    """构造归一化带通光谱响应矩阵 R: [b, B]."""
    wl = torch.linspace(0.0, 1.0, B)
    centers = torch.linspace(0.15, 0.85, b)
    R = torch.stack([torch.exp(-((wl - c) / 0.16) ** 2) for c in centers], dim=0)
    R = R / R.sum(dim=1, keepdim=True)
    return R


def degrade_spatial(z: torch.Tensor, psf: torch.Tensor, ratio: int = 4) -> torch.Tensor:
    """Y = Z B S: 分组高斯模糊 + 步长下采样."""
    B = z.shape[1]
    pad = psf.shape[0] // 2
    weight = psf.view(1, 1, psf.shape[0], psf.shape[1]).repeat(B, 1, 1, 1)
    z_pad = F.pad(z, (pad, pad, pad, pad), mode="reflect")
    blurred = F.conv2d(z_pad, weight, groups=B)
    return blurred[:, :, ::ratio, ::ratio]


def degrade_spectral(z: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """X = R Z: 光谱响应投影."""
    return torch.einsum("cb,nbhw->nchw", R, z)


def degradation_consistency_loss(
    pred: torch.Tensor,
    y_lr: torch.Tensor,
    x_msi: torch.Tensor,
    psf: torch.Tensor,
    R: torch.Tensor,
    ratio: int = 4,
) -> torch.Tensor:
    y_hat = degrade_spatial(pred, psf, ratio=ratio)
    x_hat = degrade_spectral(pred, R)
    return F.l1_loss(y_hat, y_lr) + F.l1_loss(x_hat, x_msi)


@torch.no_grad()
def evaluate_metrics(pred: torch.Tensor, gt: torch.Tensor, ratio: int = 4) -> dict[str, float]:
    pred_c = pred.clamp(0.0, 1.0)
    # mPSNR (MAX=1.0)
    mse_b = ((pred_c - gt) ** 2).mean(dim=(0, 2, 3)).clamp(min=1e-12)
    mpsnr = (10.0 * torch.log10(1.0 / mse_b)).mean().item()

    # SAM (deg)
    dot = (pred_c * gt).sum(dim=1)
    np_ = torch.linalg.norm(pred_c, dim=1).clamp(min=1e-8)
    nt_ = torch.linalg.norm(gt, dim=1).clamp(min=1e-8)
    cos = (dot / (np_ * nt_)).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    sam_deg = (torch.acos(cos) * (180.0 / math.pi)).mean().item()

    # ERGAS
    mean_b = gt.mean(dim=(0, 2, 3)).clamp(min=1e-4)
    ergas = (100.0 / ratio) * torch.sqrt((mse_b / (mean_b ** 2)).mean()).item()

    # High-frequency spatial gradient MAE
    l_spat, _ = spatial_spectral_grad_loss(pred_c, gt)
    return {
        "mPSNR": mpsnr,
        "SAM": sam_deg,
        "ERGAS": ergas,
        "GradMAE": l_spat.item(),
    }


# =====================================================================
# 3. 实验 A：acos SAM vs 1 - cos 光谱损失梯度稳定性
# =====================================================================
def run_exp_a_sam_gradient_stability() -> None:
    print("=" * 72)
    print("实验 A：SAM 光谱损失梯度数值稳定性（raw acos vs clamped acos vs 1-cos）")
    print("=" * 72)
    print(f"{'theta (deg)':>12} | {'cos(theta)':>12} | {'raw acos |g|':>14} | {'clamp acos |g|':>15} | {'1-cos |g|':>12}")
    print("-" * 72)

    target = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    angles_deg = [30.0, 5.0, 1.0, 0.1, 0.01, 0.0]

    for deg in angles_deg:
        rad = math.radians(deg)
        # 构造单位向量，与 target 夹角严格为 rad
        base = torch.tensor([math.cos(rad), math.sin(rad), 0.0], dtype=torch.float32)

        def grad_norm(mode: str) -> str:
            x = base.clone().detach().requires_grad_(True)
            cos_v = (x * target).sum() / (torch.linalg.norm(x) * torch.linalg.norm(target))
            if mode == "raw_acos":
                loss = torch.acos(cos_v)
            elif mode == "clamp_acos":
                loss = torch.acos(cos_v.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
            else:
                loss = 1.0 - cos_v
            loss.backward()
            g = x.grad.norm().item()
            if math.isnan(g):
                return "NaN"
            if math.isinf(g):
                return "Inf"
            return f"{g:.4f}"

        print(
            f"{deg:12.2f} | {math.cos(rad):12.8f} | "
            f"{grad_norm('raw_acos'):>14} | {grad_norm('clamp_acos'):>15} | {grad_norm('one_minus_cos'):>12}"
        )


# =====================================================================
# 4. 合成多地物高光谱场景（含锐利几何边缘 + 不同端元光谱曲线）
# =====================================================================
def build_synthetic_dataset(n_scenes: int = 8, B: int = 31, H: int = 32, W: int = 32) -> torch.Tensor:
    set_seed(2026)
    wl = torch.linspace(0.0, 1.0, B)
    # 4 类物理可区分端元（植被红边、水体衰减、土壤缓升、屋顶双峰）
    endmembers = torch.stack(
        [
            0.12 + 0.65 / (1.0 + torch.exp(-16.0 * (wl - 0.52))),
            0.45 * torch.exp(-2.8 * wl) + 0.06,
            0.18 + 0.50 * wl,
            0.22 + 0.45 * torch.exp(-((wl - 0.28) / 0.14) ** 2) + 0.30 * torch.exp(-((wl - 0.78) / 0.12) ** 2),
        ],
        dim=0,
    ).clamp(0.05, 0.95)  # [4, B]

    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    scenes = []
    for i in range(n_scenes):
        # 叠加多尺度锐利几何块与周期纹理，模拟城市/农田边缘
        cx = 0.25 + 0.5 * ((i * 37 % 10) / 10.0)
        cy = 0.25 + 0.5 * ((i * 53 % 10) / 10.0)
        m1 = ((xx - cx).abs() < 0.22) & ((yy - cy).abs() < 0.18)
        m2 = ((xx - (1 - cx)) ** 2 + (yy - (1 - cy)) ** 2) < 0.045
        m3 = ((torch.sin(2.0 * math.pi * (3 + i % 3) * xx) * torch.cos(2.0 * math.pi * (2 + i % 2) * yy)) > 0.35)

        abund = torch.zeros(4, H, W)
        abund[0] = 0.55 + 0.15 * torch.sin(3.0 * xx + i)
        abund[1] = m1.float() * 0.85
        abund[2] = m2.float() * 0.80
        abund[3] = m3.float() * 0.70
        abund = abund / (abund.sum(dim=0, keepdim=True) + 1e-6)

        cube = torch.einsum("kb,khw->bhw", endmembers, abund).clamp(0.02, 0.98)
        scenes.append(cube)
    return torch.stack(scenes, dim=0)  # [N, B, H, W]


# =====================================================================
# 5. 实验 B：7 类损失项 Loss 量级与梯度范数失衡诊断
# =====================================================================
def run_exp_b_gradient_magnitude_audit(gt: torch.Tensor, psf: torch.Tensor, R: torch.Tensor) -> None:
    print("\n" + "=" * 78)
    print("实验 B：同一残差状态下 7 类损失项的 Loss 值与梯度 L2 范数量级审计 (H=W=32, B=31)")
    print("=" * 78)
    y_lr = degrade_spatial(gt, psf, ratio=4)
    x_msi = degrade_spectral(gt, R)

    # 构造典型训练中期的预测误差：轻微空间模糊 + 光谱偏移 + 少量噪声
    set_seed(7)
    base_pred = F.interpolate(y_lr, size=gt.shape[-2:], mode="bilinear", align_corners=False)
    base_pred = (0.7 * gt + 0.3 * base_pred + 0.015 * torch.randn_like(gt)).clamp(0.0, 1.0)

    losses_spec = [
        ("L1", lambda p: F.l1_loss(p, gt)),
        ("L2 (MSE)", lambda p: F.mse_loss(p, gt)),
        ("Charbonnier (eps=1e-3)", lambda p: charbonnier_loss(p, gt, eps=1e-3)),
        ("Cosine-SAM (1 - cos)", lambda p: cosine_sam_loss(p, gt)),
        ("Spatial+Spectral Grad", lambda p: sum(spatial_spectral_grad_loss(p, gt))),
        ("FFT L1 (norm='ortho')", lambda p: fft_frequency_loss(p, gt, norm="ortho")),
        ("FFT L1 (norm='backward')", lambda p: fft_frequency_loss(p, gt, norm="backward")),
        ("Degrad Consistency", lambda p: degradation_consistency_loss(p, y_lr, x_msi, psf, R, ratio=4)),
    ]

    print(f"{'Loss 项':<26} | {'Loss 标量值':>12} | {'||grad||_2':>12} | {'相对 L1 梯度倍率':>16}")
    print("-" * 78)
    l1_grad_norm = None
    for name, fn in losses_spec:
        p = base_pred.clone().detach().requires_grad_(True)
        val = fn(p)
        val.backward()
        gn = p.grad.norm().item()
        if l1_grad_norm is None:
            l1_grad_norm = gn
        ratio_gn = gn / l1_grad_norm
        print(f"{name:<26} | {val.item():12.6f} | {gn:12.6f} | {ratio_gn:15.2f}x")


# =====================================================================
# 6. 实验 C：轻量融合网络在不同损失组合下的指标消融
# =====================================================================
class TinyFusionNet(nn.Module):
    def __init__(self, B: int = 31, b: int = 4, hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(B + b, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, B, 3, padding=1),
        )

    def forward(self, y_lr: torch.Tensor, x_msi: torch.Tensor) -> torch.Tensor:
        y_up = F.interpolate(y_lr, size=x_msi.shape[-2:], mode="bilinear", align_corners=False)
        return y_up + self.net(torch.cat([y_up, x_msi], dim=1))


def run_exp_c_loss_ablation(data: torch.Tensor, psf: torch.Tensor, R: torch.Tensor) -> None:
    print("\n" + "=" * 84)
    print("实验 C：固定种子与轻量融合网络（6 训 2 测，350 步 + Cosine LR）下 6 组损失消融对比")
    print("=" * 84)
    train_gt, test_gt = data[:6], data[6:]
    train_y, train_x = degrade_spatial(train_gt, psf, 4), degrade_spectral(train_gt, R)
    test_y, test_x = degrade_spatial(test_gt, psf, 4), degrade_spectral(test_gt, R)

    configs = [
        ("1. L2 Only (MSE)", lambda p, g, y, x: F.mse_loss(p, g)),
        ("2. L1 Only", lambda p, g, y, x: F.l1_loss(p, g)),
        ("3. Charbonnier (1e-3)", lambda p, g, y, x: charbonnier_loss(p, g, 1e-3)),
        (
            "4. Charb + 1.5*SAM",
            lambda p, g, y, x: charbonnier_loss(p, g, 1e-3) + 1.5 * cosine_sam_loss(p, g),
        ),
        (
            "5. Full Balanced (梯度对齐)",
            lambda p, g, y, x: charbonnier_loss(p, g, 1e-3)
            + 1.5 * cosine_sam_loss(p, g)
            + 0.15 * sum(spatial_spectral_grad_loss(p, g))
            + 0.15 * fft_frequency_loss(p, g, norm="ortho")
            + 0.10 * degradation_consistency_loss(p, y, x, psf, R, 4),
        ),
        (
            "6. Unbalanced FFT(backward)",
            lambda p, g, y, x: charbonnier_loss(p, g, 1e-3)
            + 1.0 * fft_frequency_loss(p, g, norm="backward"),
        ),
    ]

    print(f"{'损失配置':<28} | {'mPSNR (dB) ↑':>12} | {'SAM (deg) ↓':>12} | {'ERGAS ↓':>9} | {'GradMAE ↓':>10}")
    print("-" * 84)
    steps = 350
    for name, loss_fn in configs:
        set_seed(123)
        model = TinyFusionNet(B=31, b=4, hidden=48)
        opt = torch.optim.Adam(model.parameters(), lr=4e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
        for _ in range(steps):
            opt.zero_grad()
            pred = model(train_y, train_x)
            loss = loss_fn(pred, train_gt, train_y, train_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            pred_test = model(test_y, test_x)
        m = evaluate_metrics(pred_test, test_gt, ratio=4)
        print(
            f"{name:<28} | {m['mPSNR']:12.2f} | {m['SAM']:12.3f} | "
            f"{m['ERGAS']:9.3f} | {m['GradMAE']:10.5f}"
        )


if __name__ == "__main__":
    psf = make_gaussian_psf(ksize=7, sigma=1.2)
    R = make_srf(B=31, b=4)
    data = build_synthetic_dataset(n_scenes=8, B=31, H=32, W=32)

    run_exp_a_sam_gradient_stability()
    run_exp_b_gradient_magnitude_audit(data[:2], psf, R)
    run_exp_c_loss_ablation(data, psf, R)
