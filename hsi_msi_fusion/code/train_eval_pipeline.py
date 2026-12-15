"""
Day 18 实战压轴：HSI-MSI 多场景完整训练与评测流水线（SSR-Net vs HQS Deep Unfolding）
核心工程要素：
1. 场景级隔离（Scene-level Split）多场景合成数据集，杜绝空间泄漏
2. 自定义 PyTorch Dataset / DataLoader + 几何增强（翻转/旋转）
3. AdamW + Linear Warmup + CosineAnnealingLR + 混合精度 AMP（含 FP32 闭式求逆保护）
4. Checkpoint（best_ckpt.pt）自动保存与重载评测
5. 同口径四大有参考指标（mPSNR / mSSIM / SAM / ERGAS）+ 跨 PSF 退化核泛化压力测试
6. 复用 hsi_vis.py 输出科研级伪彩色 + 局部放大 + 共享色阶残差热力图 + 光谱曲线对比图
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
from torch.utils.data import DataLoader, Dataset

from hsi_vis import (
    compute_residual_map,
    compute_stretch_bounds,
    draw_rgb_with_zoom,
    make_false_color,
)


def seed_everything(seed: int = 18) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. 物理退化算子（PSF 模糊 + 下采样 + 光谱响应 SRF）
# ---------------------------------------------------------------------------
def make_gaussian_psf(kernel_size: int = 7, sigma: float = 1.2) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g2d = torch.outer(g1d, g1d)
    return g2d / g2d.sum()


def make_srf(B: int = 31, b: int = 4) -> torch.Tensor:
    """构造 400~700nm 范围的 4 通道平滑高斯光谱响应函数 R ∈ R^(b×B)，行归一化。"""
    wl = torch.linspace(400.0, 700.0, B)
    centers = torch.tensor([455.0, 525.0, 595.0, 655.0])[:b]
    widths = torch.tensor([28.0, 32.0, 32.0, 30.0])[:b]
    rows = [torch.exp(-((wl - c) / w) ** 2) for c, w in zip(centers, widths)]
    R = torch.stack(rows, dim=0)
    return R / R.sum(dim=1, keepdim=True)


class SpatialDegradation(nn.Module):
    """可微空间退化算子 B*S 及其精确伴随算子 (B*S)^T（基于 conv2d / conv_transpose2d）。"""

    def __init__(self, psf: torch.Tensor, scale: int = 4):
        super().__init__()
        self.scale = scale
        self.ksize = psf.shape[-1]
        self.pad = self.ksize // 2
        self.register_buffer("psf", psf.view(1, 1, self.ksize, self.ksize))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (N, B, H, W) -> y: (N, B, H//r, W//r)"""
        C = z.shape[1]
        weight = self.psf.expand(C, 1, self.ksize, self.ksize)
        z_pad = F.pad(z, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        blurred = F.conv2d(z_pad, weight, stride=1, groups=C)
        return blurred[:, :, :: self.scale, :: self.scale]

    def adjoint(self, y: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        """空间退化的零填充上采样 + 相关转置（近似/匹配伴随方向）。"""
        N, C, h, w = y.shape
        H, W = out_hw
        up = torch.zeros((N, C, H, W), device=y.device, dtype=y.dtype)
        up[:, :, :: self.scale, :: self.scale] = y
        weight = torch.flip(self.psf, dims=[-2, -1]).expand(C, 1, self.ksize, self.ksize)
        up_pad = F.pad(up, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        return F.conv2d(up_pad, weight, stride=1, groups=C)


# ---------------------------------------------------------------------------
# 2. 多场景高光谱数据集生成与场景级隔离（Scene-level Split）
# ---------------------------------------------------------------------------
def generate_synthetic_scene(scene_id: int, H: int = 128, W: int = 128, B: int = 31) -> np.ndarray:
    """基于物理端元线性混合模型生成独立多地物高光谱场景 Z ∈ [0, 1]^(B, H, W)。"""
    rng = np.random.default_rng(1000 + scene_id * 37)
    wl = np.linspace(400.0, 700.0, B, dtype=np.float32)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, H, dtype=np.float32),
                         np.linspace(0.0, 1.0, W, dtype=np.float32), indexing="ij")

    num_endmembers = int(rng.integers(5, 8))
    endmembers = []
    for _ in range(num_endmembers):
        base = rng.uniform(0.08, 0.25)
        slope = rng.uniform(-0.12, 0.18) * (wl - 400.0) / 300.0
        c1, w1, a1 = rng.uniform(430, 670), rng.uniform(25, 75), rng.uniform(0.20, 0.55)
        c2, w2, a2 = rng.uniform(430, 670), rng.uniform(18, 55), rng.uniform(0.08, 0.30)
        spec = base + slope + a1 * np.exp(-((wl - c1) / w1) ** 2) + a2 * np.exp(-((wl - c2) / w2) ** 2)
        endmembers.append(np.clip(spec, 0.03, 0.96))
    E = np.stack(endmembers, axis=1)  # (B, M)

    # 构造多尺度空间丰度图（背景渐变 + 几何目标 + 旋转矩形 + 高频纹理条纹）
    logits = np.zeros((num_endmembers, H, W), dtype=np.float32)
    logits[0] = 1.2 + 0.6 * np.sin(2.0 * np.pi * (xx * rng.uniform(0.6, 1.8) + yy * rng.uniform(0.5, 1.5)))

    for m in range(1, num_endmembers):
        kind = m % 3
        if kind == 1:
            # 圆盘/椭圆目标
            cx, cy = rng.uniform(0.18, 0.82), rng.uniform(0.18, 0.82)
            rx, ry = rng.uniform(0.08, 0.22), rng.uniform(0.08, 0.22)
            dist = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            logits[m] = 3.2 * (1.0 / (1.0 + np.exp(np.clip(8.0 * (dist - 1.0), -40.0, 40.0))))
        elif kind == 2:
            # 旋转矩形建筑/地块
            cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
            ang = rng.uniform(0, np.pi)
            xr = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
            yr = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
            hw, hh = rng.uniform(0.08, 0.24), rng.uniform(0.06, 0.20)
            inside = (np.abs(xr) < hw) & (np.abs(yr) < hh)
            logits[m] = 2.8 * inside.astype(np.float32)
        else:
            # 高频斜向纹理条纹（考验空间锐度与混叠抑制）
            fx, fy = rng.uniform(6.0, 14.0), rng.uniform(4.0, 12.0)
            mask = ((xx - rng.uniform(0.2, 0.8)) ** 2 + (yy - rng.uniform(0.2, 0.8)) ** 2) < rng.uniform(0.06, 0.16)
            stripe = 0.5 + 0.5 * np.sin(2.0 * np.pi * (fx * xx + fy * yy))
            logits[m] = 2.6 * stripe * mask.astype(np.float32)

    # Softmax 丰度归一化（满足非负与和为一）
    logits = logits - logits.max(axis=0, keepdims=True)
    exp_l = np.exp(logits * 2.2)
    A = exp_l / exp_l.sum(axis=0, keepdims=True)  # (M, H, W)

    # 线性混合 + 微量高频纹理调制
    cube = np.einsum("bm,mhw->bhw", E, A)
    fine_tex = 0.03 * np.sin(22.0 * np.pi * xx) * np.cos(18.0 * np.pi * yy)
    cube = np.clip(cube + fine_tex[None, :, :], 0.02, 0.98).astype(np.float32)
    return cube


class MultiSceneHSIDataset(Dataset):
    """支持随机切块 + 几何增强的多场景 HSI-MSI 数据集。"""

    def __init__(
        self,
        scenes: list[np.ndarray],
        R: torch.Tensor,
        psf: torch.Tensor,
        scale: int = 4,
        patch_size: int = 64,
        patches_per_scene: int = 24,
        is_train: bool = True,
        noise_std: float = 0.002,
    ):
        self.scenes = [torch.from_numpy(s) for s in scenes]
        self.R = R
        self.degrade = SpatialDegradation(psf, scale=scale)
        self.scale = scale
        self.patch_size = patch_size
        self.patches_per_scene = patches_per_scene if is_train else 1
        self.is_train = is_train
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.scenes) * self.patches_per_scene

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        scene = self.scenes[idx % len(self.scenes)]
        _, H, W = scene.shape
        if self.is_train:
            ps = self.patch_size
            top = random.randint(0, H - ps)
            left = random.randint(0, W - ps)
            z = scene[:, top : top + ps, left : left + ps]
            if random.random() < 0.5:
                z = torch.flip(z, dims=[-1])
            if random.random() < 0.5:
                z = torch.flip(z, dims=[-2])
            k_rot = random.randint(0, 3)
            if k_rot > 0:
                z = torch.rot90(z, k=k_rot, dims=[-2, -1])
        else:
            z = scene

        with torch.no_grad():
            y = self.degrade(z.unsqueeze(0)).squeeze(0)
            x = torch.einsum("cb,bhw->chw", self.R, z)
            if self.noise_std > 0:
                y = (y + self.noise_std * torch.randn_like(y)).clamp(0.0, 1.0)
                x = (x + self.noise_std * torch.randn_like(x)).clamp(0.0, 1.0)
        return {"Y": y, "X": x, "Z": z}


# ---------------------------------------------------------------------------
# 3. 对比模型：SSR-Net（纯数据驱动） vs HQS-Unfolding（模型驱动闭式展开）
# ---------------------------------------------------------------------------
class SSRNet(nn.Module):
    """轻量化 SSR-Net（CMMI 融合入口 + SpatR 空间重建 + SpecR 光谱精修）。"""

    def __init__(self, B: int = 31, b: int = 4, scale: int = 4, width: int = 48):
        super().__init__()
        self.scale = scale
        self.cmmi = nn.Sequential(
            nn.Conv2d(B + b, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, B, 3, padding=1),
        )
        self.spatr = nn.Sequential(
            nn.Conv2d(B, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, B, 3, padding=1),
        )
        self.specr = nn.Sequential(
            nn.Conv2d(B, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, B, 3, padding=1),
        )

    def forward(self, Y: torch.Tensor, X: torch.Tensor) -> dict[str, torch.Tensor]:
        up = F.interpolate(Y, scale_factor=self.scale, mode="bilinear", align_corners=False)
        z0 = up + self.cmmi(torch.cat([up, X], dim=1))
        z_spat = z0 + self.spatr(z0)
        z_out = z_spat + self.specr(z_spat)
        return {"out": z_out, "spat": z_spat, "stages": [z0, z_spat, z_out]}


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class MultiScaleProxBlock(nn.Module):
    """精简版多尺度 U-Net + SE 通道注意力近端去噪器（呼应 Day 17 MoG-DCN）。"""

    def __init__(self, B: int = 31, ch: int = 32):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(B, ch, 3, padding=1), nn.ReLU(inplace=True))
        self.enc2 = nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.bot = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True), SEBlock(ch))
        self.dec1 = nn.Sequential(nn.Conv2d(ch * 2, ch, 3, padding=1), nn.ReLU(inplace=True), SEBlock(ch))
        self.out = nn.Conv2d(ch, B, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        f1 = self.enc1(z)
        f2 = self.bot(self.enc2(f1))
        up = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.dec1(torch.cat([f1, up], dim=1))
        return z + self.out(fused)


class HQSUnfoldingNet(nn.Module):
    """K 阶段 HQS 深度展开网络：空间梯度步 + 光谱 FP32 闭式步 + 多尺度 SE 近端去噪器。"""

    def __init__(self, R: torch.Tensor, psf: torch.Tensor, scale: int = 4, K: int = 4, ch: int = 28):
        super().__init__()
        self.scale = scale
        self.K = K
        self.B = R.shape[1]
        self.register_buffer("R", R)
        self.degrade = SpatialDegradation(psf, scale=scale)
        self.eta = nn.ParameterList([nn.Parameter(torch.tensor(0.35)) for _ in range(K)])
        self.mu = nn.ParameterList([nn.Parameter(torch.tensor(0.30)) for _ in range(K)])
        self.proxs = nn.ModuleList([MultiScaleProxBlock(self.B, ch=ch) for _ in range(K)])

    def set_psf(self, psf: torch.Tensor) -> None:
        """测试时切换已知 PSF，展示模型驱动网络无需重训的物理算子替换能力。"""
        self.degrade.psf.copy_(psf.view_as(self.degrade.psf).to(self.degrade.psf.device))

    def forward(self, Y: torch.Tensor, X: torch.Tensor) -> dict[str, torch.Tensor]:
        Z = F.interpolate(Y, scale_factor=self.scale, mode="bilinear", align_corners=False)
        H, W = X.shape[-2:]
        stages = [Z]

        # 闭式矩阵求解在 FP32 下执行，避免 AMP FP16 下病态矩阵求逆产生 NaN
        R_f = self.R.float()
        RtR = R_f.t() @ R_f
        eyeB = torch.eye(self.B, device=Z.device, dtype=torch.float32)

        for k in range(self.K):
            eta_k = F.softplus(self.eta[k])
            res_y = self.degrade(Z) - Y
            Z_sp = Z - eta_k * self.degrade.adjoint(res_y, (H, W))

            mu_k = F.softplus(self.mu[k]).float() + 1e-3
            A_mat = RtR + mu_k * eyeB
            rhs = torch.einsum("bc,nchw->nbhw", R_f.t(), X.float()) + mu_k * Z_sp.float()
            # (N, B, H, W) -> 展平像素用 torch.linalg.solve 批量解线性方程组
            N = Z.shape[0]
            rhs_flat = rhs.reshape(N, self.B, H * W)
            Z_closed = torch.linalg.solve(A_mat.unsqueeze(0).expand(N, -1, -1), rhs_flat).reshape(N, self.B, H, W)
            Z_closed = Z_closed.to(Z.dtype)

            Z = self.proxs[k](Z_closed)
            stages.append(Z)

        return {"out": Z, "stages": stages}


# ---------------------------------------------------------------------------
# 4. 损失函数与同口径四大评价指标（mPSNR / mSSIM / SAM / ERGAS）
# ---------------------------------------------------------------------------
def ssr_loss(pred: dict[str, torch.Tensor], gt: torch.Tensor, alpha: float = 0.5, beta: float = 0.5) -> torch.Tensor:
    z = pred["out"]
    z_spat = pred["spat"]
    l_pix = F.l1_loss(z, gt)
    # 空间一阶梯度损失（监督 SpatR）
    dx_p, dx_g = z_spat[:, :, :, 1:] - z_spat[:, :, :, :-1], gt[:, :, :, 1:] - gt[:, :, :, :-1]
    dy_p, dy_g = z_spat[:, :, 1:, :] - z_spat[:, :, :-1, :], gt[:, :, 1:, :] - gt[:, :, :-1, :]
    l_spat = F.l1_loss(dx_p, dx_g) + F.l1_loss(dy_p, dy_g)
    # 光谱一阶梯度损失（监督最终 SpecR 输出）
    dl_p, dl_g = z[:, 1:, :, :] - z[:, :-1, :, :], gt[:, 1:, :, :] - gt[:, :-1, :, :]
    l_spec = F.l1_loss(dl_p, dl_g)
    return l_pix + alpha * l_spat + beta * l_spec


def unfolding_loss(pred: dict[str, torch.Tensor], gt: torch.Tensor) -> torch.Tensor:
    stages = pred["stages"]
    l_main = F.l1_loss(stages[-1], gt)
    l_aux = sum(F.l1_loss(s, gt) for s in stages[1:-1]) / max(1, len(stages) - 2)
    return l_main + 0.1 * l_aux


def _ssim_2d(img1: np.ndarray, img2: np.ndarray, data_range: float = 1.0) -> float:
    """简明无外依 2D SSIM（局部均值/方差滑窗近似，口径透明可复现）。"""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    t1 = torch.from_numpy(img1[None, None]).float()
    t2 = torch.from_numpy(img2[None, None]).float()
    mu1 = F.avg_pool2d(t1, 7, stride=1, padding=3)
    mu2 = F.avg_pool2d(t2, 7, stride=1, padding=3)
    s1 = F.avg_pool2d(t1 * t1, 7, stride=1, padding=3) - mu1 * mu1
    s2 = F.avg_pool2d(t2 * t2, 7, stride=1, padding=3) - mu2 * mu2
    s12 = F.avg_pool2d(t1 * t2, 7, stride=1, padding=3) - mu1 * mu2
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
    return float((num / den.clamp_min(1e-12)).mean())


def compute_hsi_metrics(gt: np.ndarray, est: np.ndarray, scale: int = 4) -> dict[str, float]:
    """gt, est: (B, H, W), 范围 [0, 1]，返回 mPSNR / mSSIM / SAM(deg) / ERGAS。"""
    gt = np.clip(gt.astype(np.float64), 0.0, 1.0)
    est = np.clip(est.astype(np.float64), 0.0, 1.0)
    B = gt.shape[0]

    # mPSNR（逐波段 PSNR 均值，MAX=1.0）
    mse_b = np.mean((gt - est) ** 2, axis=(1, 2))
    mpsnr = float(np.mean(10.0 * np.log10(1.0 / np.maximum(mse_b, 1e-12))))

    # mSSIM（逐波段 SSIM 均值）
    mssim = float(np.mean([_ssim_2d(gt[b], est[b], 1.0) for b in range(B)]))

    # SAM（度）
    g_flat = gt.reshape(B, -1)
    e_flat = est.reshape(B, -1)
    dot = np.sum(g_flat * e_flat, axis=0)
    denom = np.linalg.norm(g_flat, axis=0) * np.linalg.norm(e_flat, axis=0)
    cos_val = np.clip(dot / np.maximum(denom, 1e-12), -1.0, 1.0)
    sam = float(np.degrees(np.mean(np.arccos(cos_val))))

    # ERGAS
    mean_b = np.maximum(np.mean(gt, axis=(1, 2)), 1e-6)
    ergas = float((100.0 / scale) * np.sqrt(np.mean(mse_b / (mean_b ** 2))))
    return {"mPSNR": mpsnr, "mSSIM": mssim, "SAM": sam, "ERGAS": ergas}


# ---------------------------------------------------------------------------
# 5. 训练循环（Warmup + Cosine + AMP + Checkpoint）与评测
# ---------------------------------------------------------------------------
@dataclass
class TrainResult:
    name: str
    params: int
    train_sec: float
    peak_mem_mb: float
    best_val_psnr: float
    ckpt_path: Path


def train_model(
    name: str,
    model: nn.Module,
    loss_fn,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    use_amp: bool,
    ckpt_dir: Path,
) -> TrainResult:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup_epochs = max(2, epochs // 10)

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}_best.pt"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    best_val = -1.0

    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            Y = batch["Y"].to(device, non_blocking=True)
            X = batch["X"].to(device, non_blocking=True)
            Z = batch["Z"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                pred = model(Y, X)
                loss = loss_fn(pred, Z)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        # 每 5 轮及最后一轮在独立验证集评测并保存最佳权重
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            val_metrics = evaluate_model(model, val_loader, device, scale=4)
            if val_metrics["mPSNR"] > best_val:
                best_val = val_metrics["mPSNR"]
                torch.save(
                    {"epoch": ep + 1, "val_psnr": best_val, "state_dict": model.state_dict()},
                    ckpt_path,
                )

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    else:
        peak_mb = 0.0
    train_sec = time.perf_counter() - t0
    params = sum(p.numel() for p in model.parameters())
    return TrainResult(name, params, train_sec, peak_mb, best_val, ckpt_path)


@torch.no_grad()
def evaluate_model(
    model: nn.Module | None,
    loader: DataLoader,
    device: torch.device,
    scale: int = 4,
    collect_first: bool = False,
) -> dict[str, float] | tuple[dict[str, float], np.ndarray, np.ndarray]:
    if model is not None:
        model.eval()
    agg = {"mPSNR": [], "mSSIM": [], "SAM": [], "ERGAS": []}
    first_gt = first_est = None

    for batch in loader:
        Y = batch["Y"].to(device)
        X = batch["X"].to(device)
        Z = batch["Z"].numpy()
        if model is None:
            est = F.interpolate(Y, scale_factor=scale, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        else:
            est = model(Y, X)["out"].clamp(0.0, 1.0)
        est_np = est.cpu().numpy()
        for i in range(Z.shape[0]):
            m = compute_hsi_metrics(Z[i], est_np[i], scale=scale)
            for k in agg:
                agg[k].append(m[k])
            if collect_first and first_gt is None:
                first_gt = Z[i]
                first_est = est_np[i]

    avg = {k: float(np.mean(v)) for k, v in agg.items()}
    if collect_first:
        return avg, first_gt, first_est
    return avg


def save_comparison_panel(
    gt_bhw: np.ndarray,
    bic_bhw: np.ndarray,
    ssr_bhw: np.ndarray,
    hqs_bhw: np.ndarray,
    metrics_bic: dict[str, float],
    metrics_ssr: dict[str, float],
    metrics_hqs: dict[str, float],
    save_path: Path,
) -> None:
    """复用 hsi_vis.py 绘制 2x4 科研级对比面板（伪彩色+ROI放大 / 共享色阶残差 / 光谱曲线）。"""
    gt = np.transpose(gt_bhw, (1, 2, 0))
    bic = np.transpose(bic_bhw, (1, 2, 0))
    ssr = np.transpose(ssr_bhw, (1, 2, 0))
    hqs = np.transpose(hqs_bhw, (1, 2, 0))

    rgb_bands = (25, 14, 5)
    bounds = compute_stretch_bounds(gt, rgb_bands, 2.0, 98.0)
    roi = (36, 44, 34, 34)
    py, px = 52, 60
    wavelengths = np.linspace(400, 700, gt.shape[-1])

    res_bic = compute_residual_map(gt, bic, mode="mae")
    res_ssr = compute_residual_map(gt, ssr, mode="mae")
    res_hqs = compute_residual_map(gt, hqs, mode="mae")
    shared_vmax = float(np.percentile(np.concatenate([res_bic.ravel(), res_ssr.ravel(), res_hqs.ravel()]), 99.5))

    fig, axes = plt.subplots(2, 4, figsize=(14.2, 7.2), dpi=160)
    draw_rgb_with_zoom(axes[0, 0], make_false_color(gt, rgb_bands, bounds), roi, "GT (Unseen Test Scene)")
    draw_rgb_with_zoom(axes[0, 1], make_false_color(bic, rgb_bands, bounds), roi, f"Bicubic ({metrics_bic['mPSNR']:.2f} dB)")
    draw_rgb_with_zoom(axes[0, 2], make_false_color(ssr, rgb_bands, bounds), roi, f"SSR-Net ({metrics_ssr['mPSNR']:.2f} dB)")
    draw_rgb_with_zoom(axes[0, 3], make_false_color(hqs, rgb_bands, bounds), roi, f"HQS-Unfolding ({metrics_hqs['mPSNR']:.2f} dB)")

    # 左下：典型像素光谱曲线对比
    ax_sp = axes[1, 0]
    ax_sp.plot(wavelengths, gt[py, px], color="#111827", lw=2.2, label="GT")
    ax_sp.plot(wavelengths, bic[py, px], color="#9CA3AF", lw=1.4, ls=":", label="Bicubic")
    ax_sp.plot(wavelengths, ssr[py, px], color="#2563EB", lw=1.6, ls="--", label="SSR-Net")
    ax_sp.plot(wavelengths, hqs[py, px], color="#DC2626", lw=1.6, ls="-.", label="HQS-Unfolding")
    ax_sp.set_title(f"Pixel ({py}, {px}) Spectral Curve", fontsize=10, fontweight="bold")
    ax_sp.set_xlabel("Wavelength (nm)")
    ax_sp.set_ylabel("Reflectance")
    ax_sp.grid(alpha=0.3)
    ax_sp.legend(frameon=False, fontsize=8)

    # 下排右三：统一色阶 MAE 残差热力图
    for ax, res, title in [
        (axes[1, 1], res_bic, f"Bicubic MAE={res_bic.mean():.4f}"),
        (axes[1, 2], res_ssr, f"SSR-Net MAE={res_ssr.mean():.4f}"),
        (axes[1, 3], res_hqs, f"HQS-Unfolding MAE={res_hqs.mean():.4f}"),
    ]:
        im = ax.imshow(res, cmap="inferno", vmin=0.0, vmax=shared_vmax)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    cbar = fig.colorbar(im, ax=[axes[1, 1], axes[1, 2], axes[1, 3]], fraction=0.025, pad=0.02)
    cbar.set_label(f"Shared MAE Scale [0, {shared_vmax:.3f}]", fontsize=9)
    fig.suptitle("Day 18 Multi-Scene Benchmark: Bicubic vs SSR-Net vs HQS-Unfolding (r=4, Unseen Test Set)", fontsize=12, fontweight="bold")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    seed_everything(18)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__}")

    B, b, scale = 31, 4, 4
    R = make_srf(B=B, b=b)
    psf_train = make_gaussian_psf(kernel_size=7, sigma=1.2)
    psf_shift = make_gaussian_psf(kernel_size=7, sigma=2.2)  # 退化核失配压力测试

    # 1. 严格场景级切分：16 景训练 / 4 景验证 / 4 景独立测试
    all_scenes = [generate_synthetic_scene(i, H=128, W=128, B=B) for i in range(24)]
    train_ds = MultiSceneHSIDataset(all_scenes[:16], R, psf_train, scale=scale, patch_size=64, patches_per_scene=20, is_train=True)
    val_ds = MultiSceneHSIDataset(all_scenes[16:20], R, psf_train, scale=scale, is_train=False)
    test_ds = MultiSceneHSIDataset(all_scenes[20:24], R, psf_train, scale=scale, is_train=False)
    shift_ds = MultiSceneHSIDataset(all_scenes[20:24], R, psf_shift, scale=scale, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)
    shift_loader = DataLoader(shift_ds, batch_size=4, shuffle=False)

    repo_root = Path(__file__).resolve().parents[2]
    ckpt_dir = repo_root / "output" / "day18_ckpts"
    fig_path = repo_root / "hsi_msi_fusion" / "assets" / "2026-12-15_ssr_vs_unfolding.png"
    epochs = 35

    # 2. Bicubic 基线
    m_bic, gt0, bic0 = evaluate_model(None, test_loader, device, scale=scale, collect_first=True)
    m_bic_shift = evaluate_model(None, shift_loader, device, scale=scale)

    # 3. 训练并评测 SSR-Net（AMP）
    seed_everything(18)
    ssr = SSRNet(B=B, b=b, scale=scale, width=48)
    res_ssr = train_model("ssr_net", ssr, ssr_loss, train_loader, val_loader, device, epochs=epochs, lr=2e-3, use_amp=True, ckpt_dir=ckpt_dir)
    ssr.load_state_dict(torch.load(res_ssr.ckpt_path, map_location=device, weights_only=True)["state_dict"])
    m_ssr, _, ssr0 = evaluate_model(ssr, test_loader, device, scale=scale, collect_first=True)
    m_ssr_shift = evaluate_model(ssr, shift_loader, device, scale=scale)

    # 4. 训练并评测 HQS-Unfolding（AMP + FP32 闭式保护）
    seed_everything(18)
    hqs = HQSUnfoldingNet(R=R, psf=psf_train, scale=scale, K=4, ch=28)
    res_hqs = train_model("hqs_unfolding", hqs, unfolding_loss, train_loader, val_loader, device, epochs=epochs, lr=2e-3, use_amp=True, ckpt_dir=ckpt_dir)
    hqs.load_state_dict(torch.load(res_hqs.ckpt_path, map_location=device, weights_only=True)["state_dict"])
    m_hqs, _, hqs0 = evaluate_model(hqs, test_loader, device, scale=scale, collect_first=True)

    # 4b. 退化核失配压力测试：盲用旧 PSF vs 物理替换新 PSF（零重训）
    m_hqs_shift_blind = evaluate_model(hqs, shift_loader, device, scale=scale)
    hqs.set_psf(psf_shift)
    m_hqs_shift_adapted = evaluate_model(hqs, shift_loader, device, scale=scale)

    # 5. 生成可视化面板
    save_comparison_panel(gt0, bic0, ssr0, hqs0, m_bic, m_ssr, m_hqs, fig_path)

    summary = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "pytorch": torch.__version__,
        "epochs": epochs,
        "matched_test": {
            "Bicubic": m_bic,
            "SSR-Net": {**m_ssr, "params": res_ssr.params, "train_sec": round(res_ssr.train_sec, 2), "peak_mem_mb": round(res_ssr.peak_mem_mb, 1)},
            "HQS-Unfolding": {**m_hqs, "params": res_hqs.params, "train_sec": round(res_hqs.train_sec, 2), "peak_mem_mb": round(res_hqs.peak_mem_mb, 1)},
        },
        "psf_shift_test_sigma_2.2": {
            "Bicubic": m_bic_shift,
            "SSR-Net": m_ssr_shift,
            "HQS-Unfolding (old PSF)": m_hqs_shift_blind,
            "HQS-Unfolding (swap PSF, 0 retrain)": m_hqs_shift_adapted,
        },
        "figure_path": str(fig_path),
        "figure_kb": round(fig_path.stat().st_size / 1024.0, 1),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
