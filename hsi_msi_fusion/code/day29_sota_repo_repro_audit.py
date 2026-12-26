"""Day 29 Demo: HSI-MSI 开源仓库复现口径审计器（Quantifying Silent Repro Gaps）.

量化复现第 2 个 SOTA 开源仓库（MHF-Net / MoG-DCN / Fusformer / MST++ 等）时最常导致
"跑出来差 0.5~4 dB" 的 4 类隐形口径差异：
1. 数据缩放/归一化口径（global 65535 vs per-scene max）对 mPSNR / gPSNR 的虚高/失真；
2. 评价指标口径（mPSNR vs gPSNR、SAM 弧度 vs 角度、MAX=1.0 vs MAX=GT.max()）；
3. 轴序转置误用（HWC vs WHC）与通道错位灾难；
4. state_dict 权重对齐检查（剥离 DataParallel `module.` 前缀并禁止 silent `strict=False` 漏载）。

零外网依赖，仅使用 Python 标准库 + NumPy（若无 NumPy 自动降级? 本仓库 Anaconda 含 NumPy）。
"""

from __future__ import annotations

import math
import numpy as np


def compute_mpsnr(gt: np.ndarray, pred: np.ndarray, data_range: float = 1.0) -> float:
    """按波段平均 PSNR (H, W, B)。"""
    mse_b = np.mean((gt - pred) ** 2, axis=(0, 1))
    mse_b = np.maximum(mse_b, 1e-12)
    return float(np.mean(10.0 * np.log10((data_range ** 2) / mse_b)))


def compute_gpsnr(gt: np.ndarray, pred: np.ndarray, data_range: float = 1.0) -> float:
    """全局 MSE PSNR (Jensen 不等式下恒 <= mPSNR)。"""
    mse_g = max(float(np.mean((gt - pred) ** 2)), 1e-12)
    return float(10.0 * np.log10((data_range ** 2) / mse_g))


def compute_sam_deg(gt: np.ndarray, pred: np.ndarray) -> float:
    """像素级光谱角映射（角度制 deg）。"""
    dot = np.sum(gt * pred, axis=-1)
    n1 = np.linalg.norm(gt, axis=-1)
    n2 = np.linalg.norm(pred, axis=-1)
    cos = np.clip(dot / np.maximum(n1 * n2, 1e-12), -1.0, 1.0)
    return float(np.mean(np.degrees(np.arccos(cos))))


def compute_ergas(gt: np.ndarray, pred: np.ndarray, ratio: int = 4) -> float:
    """ERGAS 全局相对合成误差。"""
    rmse_b = np.sqrt(np.mean((gt - pred) ** 2, axis=(0, 1)))
    mean_b = np.maximum(np.mean(gt, axis=(0, 1)), 1e-8)
    return float((100.0 / ratio) * np.sqrt(np.mean((rmse_b / mean_b) ** 2)))


def audit_state_dict_keys(
    model_keys: dict[str, tuple[int, ...]],
    ckpt_keys: dict[str, tuple[int, ...]],
) -> dict:
    """模拟 PyTorch 权重加载预检：剥离 `module.` 前缀并检测漏载/多余/形状不匹配。"""
    normalized = {k.removeprefix("module."): v for k, v in ckpt_keys.items()}
    missing = sorted(k for k in model_keys if k not in normalized)
    unexpected = sorted(k for k in normalized if k not in model_keys)
    shape_mismatch = sorted(
        (k, model_keys[k], normalized[k])
        for k in model_keys
        if k in normalized and model_keys[k] != normalized[k]
    )
    matched = len(model_keys) - len(missing) - len(shape_mismatch)
    return {
        "total_model_keys": len(model_keys),
        "matched": matched,
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatch": shape_mismatch,
        "coverage_pct": 100.0 * matched / max(len(model_keys), 1),
    }


def make_synthetic_hsi(seed: int = 42, h: int = 64, w: int = 64, bands: int = 31) -> tuple[np.ndarray, np.ndarray]:
    """构造含平滑空间边缘 + 非均匀波段能量的合成 HSI 真值与预测图。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    spatial = 0.2 + 0.5 * ((xx > 16) & (xx < 48) & (yy > 12) & (yy < 52)).astype(np.float64)
    spatial += 0.15 * np.sin(2 * np.pi * xx / 24.0) * np.cos(2 * np.pi * yy / 32.0)
    spatial = np.clip(spatial, 0.02, 0.88)

    wl = np.linspace(400.0, 700.0, bands)
    spec_curve = 0.35 + 0.45 * np.exp(-0.5 * ((wl - 550.0) / 65.0) ** 2)
    gt = spatial[..., None] * spec_curve[None, None, :]

    # 模拟不同波段误差方差不均匀（亮波段误差略大，暗波段误差略小）
    noise_scale = 0.008 + 0.022 * np.linspace(0.2, 1.0, bands)
    pred = np.clip(gt + rng.normal(0.0, 1.0, size=gt.shape) * noise_scale[None, None, :], 0.0, 1.0)
    return gt, pred


def main() -> None:
    print("=== Day 29 HSI-MSI 开源仓库复现口径审计 ===")
    gt, pred = make_synthetic_hsi()
    gt_max = float(gt.max())

    # 1. 同一张图，不同指标口径的巨大分差
    m_psnr_1 = compute_mpsnr(gt, pred, data_range=1.0)
    g_psnr_1 = compute_gpsnr(gt, pred, data_range=1.0)
    m_psnr_max = compute_mpsnr(gt, pred, data_range=gt_max)
    sam_deg = compute_sam_deg(gt, pred)
    sam_rad = math.radians(sam_deg)
    ergas = compute_ergas(gt, pred, ratio=4)

    print("\n[1. 同一预测结果的指标口径分差]")
    print(f"  gt.max() = {gt_max:.4f}")
    print(f"  mPSNR (MAX=1.0)    = {m_psnr_1:.2f} dB")
    print(f"  gPSNR (MAX=1.0)    = {g_psnr_1:.2f} dB  (较 mPSNR 低 {m_psnr_1 - g_psnr_1:.2f} dB)")
    print(f"  mPSNR (MAX=gt.max) = {m_psnr_max:.2f} dB  (较 MAX=1.0 偏差 {m_psnr_max - m_psnr_1:+.2f} dB)")
    print(f"  SAM (deg vs rad)   = {sam_deg:.3f} deg vs {sam_rad:.4f} rad (相差 {sam_deg / sam_rad:.2f}x)")
    print(f"  ERGAS (r=4)        = {ergas:.3f}")

    # 2. per-scene max 归一化 vs 全局固定 1.0 归一化
    gt_norm = gt / gt_max
    pred_norm = pred / gt_max
    m_psnr_norm = compute_mpsnr(gt_norm, pred_norm, data_range=1.0)
    print("\n[2. per-scene max 归一化对比]")
    print(f"  global MAX=1.0 口径 mPSNR    = {m_psnr_1:.2f} dB")
    print(f"  per-scene max 归一化 mPSNR   = {m_psnr_norm:.2f} dB  (口径偏差 {m_psnr_norm - m_psnr_1:+.2f} dB)")

    # 3. 轴序转置灾难（模拟 HDF5 读取后忘记 transpose(1,0,2)）
    pred_transposed = np.transpose(pred, (1, 0, 2))
    print("\n[3. HDF5/MATLAB 轴序漏转置 (H,W,B) -> (W,H,B)]")
    print(f"  正确轴序 mPSNR = {m_psnr_1:.2f} dB, SAM = {sam_deg:.3f} deg")
    print(f"  漏转置   mPSNR = {compute_mpsnr(gt, pred_transposed, 1.0):.2f} dB, SAM = {compute_sam_deg(gt, pred_transposed):.3f} deg")

    # 4. state_dict 权重键名与形状对齐预检
    model_spec = {
        "head.weight": (48, 34, 3, 3),
        "head.bias": (48,),
        "stage1.s_msa.temp": (4, 1, 1),
        "stage1.proj.weight": (48, 48, 1, 1),
        "tail.weight": (31, 48, 3, 3),
    }
    ckpt_spec = {
        "module.head.weight": (48, 34, 3, 3),
        "module.head.bias": (48,),
        "module.stage1.s_msa.scale": (4, 1, 1),  # 命名改了！
        "module.stage1.proj.weight": (48, 48, 1, 1),
        "module.tail.weight": (128, 48, 3, 3),   # 波段数不匹配（Pavia vs CAVE）！
        "module.unused_aux.weight": (16, 16, 1, 1),
    }
    audit = audit_state_dict_keys(model_spec, ckpt_spec)
    print("\n[4. state_dict 权重加载预检（剥离 module. 后）]")
    print(f"  匹配率: {audit['matched']}/{audit['total_model_keys']} ({audit['coverage_pct']:.1f}%)")
    print(f"  missing:        {audit['missing']}")
    print(f"  unexpected:     {audit['unexpected']}")
    print(f"  shape_mismatch: {audit['shape_mismatch']}")


if __name__ == "__main__":
    main()
