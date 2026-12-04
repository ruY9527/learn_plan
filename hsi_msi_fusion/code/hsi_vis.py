"""
HSI-MSI 图像融合科研可视化基础工具箱（Day 6 底座）
支持：
1. 共享拉伸口径的 RGB 伪彩色合成（2%~98% 百分位线性拉伸）
2. 局部放大对比框（Zoom-in ROI Inset）
3. 共享色阶（统一 vmax）误差残差热力图（Residual Error Map）
4. 典型地物单像素光谱曲线对比图（Spectral Signature Plot）
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def compute_stretch_bounds(cube: np.ndarray, bands: tuple[int, int, int], p_low: float = 2.0, p_high: float = 98.0):
    """基于参考真值（GT）计算伪彩色三通道的百分位拉伸上下界，供所有对比方法共享。"""
    rgb = cube[:, :, list(bands)].astype(np.float32)
    lows = np.percentile(rgb, p_low, axis=(0, 1))
    highs = np.percentile(rgb, p_high, axis=(0, 1))
    return lows, np.maximum(highs, lows + 1e-6)


def make_false_color(
    cube: np.ndarray,
    bands: tuple[int, int, int],
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    p_low: float = 2.0,
    p_high: float = 98.0,
) -> np.ndarray:
    """提取指定 (R, G, B) 波段并做线性拉伸至 [0, 1]；对比实验务必传入 GT 的 bounds。"""
    rgb = cube[:, :, list(bands)].astype(np.float32)
    lows, highs = compute_stretch_bounds(cube, bands, p_low, p_high) if bounds is None else bounds
    return np.clip((rgb - lows[None, None, :]) / (highs - lows)[None, None, :], 0.0, 1.0)


def compute_residual_map(ref: np.ndarray, est: np.ndarray, mode: str = "mae") -> np.ndarray:
    """计算空间二维残差热力图：mode='mae' 为跨波段平均绝对误差，'rmse' 为逐像素均方根误差。"""
    diff = ref.astype(np.float32) - est.astype(np.float32)
    if mode == "rmse":
        return np.sqrt(np.mean(diff ** 2, axis=-1))
    return np.mean(np.abs(diff), axis=-1)


def draw_rgb_with_zoom(ax, rgb: np.ndarray, roi: tuple[int, int, int, int], title: str):
    """在坐标轴上绘制伪彩色图，标注 ROI 框并在右下角嵌入局部放大图。"""
    y0, x0, h, w = roi
    ax.imshow(rgb)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.axis("off")
    ax.add_patch(Rectangle((x0, y0), w, h, linewidth=1.4, edgecolor="#EF4444", facecolor="none"))
    inset = ax.inset_axes([0.56, 0.04, 0.40, 0.40])
    inset.imshow(rgb[y0 : y0 + h, x0 : x0 + w])
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_edgecolor("#EF4444")
        spine.set_linewidth(1.4)


def run_demo(save_path: Path):
    """用合成 31 波段场景（400~700 nm）生成四合一科研可视化示范图。"""
    rng = np.random.default_rng(6)
    H, W, B = 96, 96, 31
    wavelengths = np.linspace(400, 700, B)
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")

    # 构造两种光谱指纹明显不同的地物区域（背景 + 中心高频圆盘/条纹）
    mask_obj = ((xx - 0.55) ** 2 + (yy - 0.48) ** 2) < 0.055
    stripes = 0.14 * np.sin(14 * np.pi * xx) * (yy > 0.55)
    spec_bg = 0.25 + 0.35 * np.exp(-((wavelengths - 540) / 75) ** 2)
    spec_obj = 0.18 + 0.60 * np.exp(-((wavelengths - 635) / 55) ** 2) + 0.15 * np.exp(-((wavelengths - 455) / 40) ** 2)

    gt = np.empty((H, W, B), dtype=np.float32)
    for b in range(B):
        base = np.where(mask_obj, spec_obj[b], spec_bg[b]) + stripes * (0.5 + 0.5 * b / B)
        gt[:, :, b] = np.clip(base + 0.015 * rng.standard_normal((H, W)), 0.02, 0.98)

    # 构造两个融合候选：方法 A（空间边缘模糊） vs 方法 B（细节更锐利但轻微光谱漂移）
    pad = np.pad(gt, ((2, 2), (2, 2), (0, 0)), mode="reflect")
    est_a = sum(pad[i : H + i, j : W + j, :] for i in range(5) for j in range(5)) / 25.0
    drift = 1.0 + 0.04 * np.sin(np.linspace(0, 2 * np.pi, B))
    est_b = np.clip(gt * drift[None, None, :] + 0.008 * rng.standard_normal(gt.shape), 0.0, 1.0)

    rgb_bands = (25, 14, 5)  # 约 650 nm (R), 540 nm (G), 450 nm (B)
    shared_bounds = compute_stretch_bounds(gt, rgb_bands, 2.0, 98.0)
    roi = (26, 36, 28, 28)   # 覆盖圆盘边界的高频 ROI
    py, px = 44, 52          # 典型目标像素

    res_a = compute_residual_map(gt, est_a, mode="mae")
    res_b = compute_residual_map(gt, est_b, mode="mae")
    shared_vmax = float(np.percentile(np.concatenate([res_a.ravel(), res_b.ravel()]), 99.5))

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), dpi=180)
    draw_rgb_with_zoom(axes[0, 0], make_false_color(gt, rgb_bands, shared_bounds), roi, "GT (False Color + Zoom)")
    draw_rgb_with_zoom(axes[0, 1], make_false_color(est_a, rgb_bands, shared_bounds), roi, "Method A (Over-smoothed)")
    draw_rgb_with_zoom(axes[0, 2], make_false_color(est_b, rgb_bands, shared_bounds), roi, "Method B (Sharp + Slight Drift)")

    # 残差热力图：强制使用感知均匀色图 inferno 与统一 shared_vmax
    axes[1, 0].plot(wavelengths, gt[py, px], color="#111827", lw=2.0, label="GT")
    axes[1, 0].plot(wavelengths, est_a[py, px], color="#2563EB", lw=1.6, ls="--", label="Method A")
    axes[1, 0].plot(wavelengths, est_b[py, px], color="#DC2626", lw=1.6, ls=":", label="Method B")
    axes[1, 0].set_title(f"Pixel ({py}, {px}) Spectral Curve", fontsize=10, fontweight="bold")
    axes[1, 0].set_xlabel("Wavelength (nm)")
    axes[1, 0].set_ylabel("Reflectance")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend(frameon=False, fontsize=8)

    im_a = axes[1, 1].imshow(res_a, cmap="inferno", vmin=0.0, vmax=shared_vmax)
    axes[1, 1].set_title(f"Residual A (MAE={res_a.mean():.4f})", fontsize=10, fontweight="bold")
    axes[1, 1].axis("off")

    im_b = axes[1, 2].imshow(res_b, cmap="inferno", vmin=0.0, vmax=shared_vmax)
    axes[1, 2].set_title(f"Residual B (MAE={res_b.mean():.4f})", fontsize=10, fontweight="bold")
    axes[1, 2].axis("off")

    cbar = fig.colorbar(im_b, ax=[axes[1, 1], axes[1, 2]], fraction=0.032, pad=0.02)
    cbar.set_label(f"Shared MAE Scale [0, {shared_vmax:.3f}]", fontsize=9)
    fig.suptitle("HSI-MSI Research Visualization Standard Panel (Shared Stretch & Shared Residual Scale)", fontsize=12, fontweight="bold")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved panel: {save_path}")
    print(f"Shared RGB 2%-98% bounds low={np.round(shared_bounds[0], 4)}, high={np.round(shared_bounds[1], 4)}")
    print(f"Residual A mean={res_a.mean():.4f}, max={res_a.max():.4f} | Residual B mean={res_b.mean():.4f}, max={res_b.max():.4f} | shared_vmax={shared_vmax:.4f}")


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parents[1] / "assets" / "2026-12-03_vis_demo.png"
    run_demo(out_file)
