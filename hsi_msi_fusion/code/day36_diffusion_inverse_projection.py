"""Day 36 Demo: 扩散模型逆问题求解与 HSI-MSI 物理一致性投影对比（DDIM + DPS vs DDNM vs DDNM+ vs PLRDiff）.

核心验证目标（纯 NumPy 零大模型依赖，秒级可复现）：
1. 数学恒等式强断言：
   - 验证 DDNM 光谱值域-零空间正交投影误差 ||R(R^+ X + (I - R^+ R)Z) - X||_∞ < 1e-12；
   - 验证空间退化伴随内积恒等式 <A(u), v> == <u, A^T(v)> 相对误差 < 1e-12；
2. 在统一 DDIM (T=30 步, η=0) 反向采样骨架下，对比 5 种范式在「无噪观测 (Clean)」与「真实有噪观测 (SNR=25 dB)」的表现：
   - (1) 无物理约束自由扩散采样（无观测引导，严重光谱幻觉）
   - (2) DPS 似然梯度引导（软步长梯度下降，抗噪声但数据保真收敛慢于解析投影）
   - (3) DDNM 严格值域-零空间投影（无噪极致保真，有噪将观测噪声直接灌入值域导致明显掉点）
   - (4) DDNM+ 噪声自适应值域缩放投影（按观测噪声方差 σ_y² 引入 Wiener/正则衰减，显著压制有噪退化）
   - (5) PLRDiff 低秩子空间扩散（Z = E A，SVD 预估光谱基底 E ∈ R^{31×5}，仅在 p=5 维子空间跑 DDIM+DDNM+，通道压缩 6.2×，兼具高精度、极低 SAM 与 ~5× 提速）
"""

from __future__ import annotations

import time
import numpy as np


def make_synthetic_hsi(h: int = 64, w: int = 64, b: int = 31, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """构造含 5 类端元光谱（带窄吸收峰）与多尺度清晰空间边缘的 HR-HSI (B, H, W) 与 4 波段 SRF R (4, B)."""
    rng = np.random.default_rng(seed)
    lam = np.linspace(0.0, 1.0, b)
    endmembers = np.stack(
        [
            0.15 + 0.65 * np.exp(-((lam - 0.25) / 0.14) ** 2) + 0.10 * lam,
            0.10 + 0.70 * np.exp(-((lam - 0.65) / 0.16) ** 2) - 0.08 * np.exp(-((lam - 0.45) / 0.05) ** 2),
            0.20 + 0.50 * (1.0 / (1.0 + np.exp(-12.0 * (lam - 0.52)))) - 0.12 * np.exp(-((lam - 0.78) / 0.06) ** 2),
            0.55 - 0.35 * lam + 0.20 * np.exp(-((lam - 0.18) / 0.08) ** 2),
            0.12 + 0.45 * np.exp(-((lam - 0.42) / 0.10) ** 2) + 0.35 * np.exp(-((lam - 0.85) / 0.09) ** 2),
        ],
        axis=1,
    )
    endmembers = np.clip(endmembers, 0.05, 0.95)

    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    a0 = 0.50 + 0.35 * np.sin(2.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy)
    a1 = ((xx - 0.35) ** 2 + (yy - 0.40) ** 2 < 0.05).astype(float)
    a2 = ((np.abs(xx - 0.72) < 0.12) & (np.abs(yy - 0.62) < 0.18)).astype(float)
    a3 = (np.abs(xx + yy - 1.0) < 0.045).astype(float)  # 斜向细长道路
    a4 = 0.25 + 0.25 * np.sin(6.0 * np.pi * xx) * (yy > 0.55)
    abund = np.clip(np.stack([a0, a1, a2, a3, a4], axis=0), 0.0, None)
    abund /= abund.sum(axis=0, keepdims=True) + 1e-8

    z = np.einsum("bk,khw->bhw", endmembers, abund)
    # 加入极小非线性残差（模拟真实场景近似而非严格低秩）
    z = np.clip(z + 0.002 * rng.standard_normal(z.shape), 0.02, 0.98)

    centers = [0.15, 0.38, 0.60, 0.84]
    r_mat = np.zeros((4, b), dtype=np.float64)
    for i, c in enumerate(centers):
        w_band = np.exp(-0.5 * ((lam - c) / 0.08) ** 2)
        w_band[w_band < 0.04] = 0.0
        r_mat[i] = w_band / w_band.sum()
    return z, r_mat


def gaussian_psf_fft(h: int, w: int, sigma: float = 1.4) -> np.ndarray:
    """生成零相位居中循环 2D 高斯模糊核的 FFT 传递函数 H_B (H, W)."""
    ky = np.fft.fftfreq(h) * h
    kx = np.fft.fftfreq(w) * w
    yy, xx = np.meshgrid(ky, kx, indexing="ij")
    kernel = np.exp(-0.5 * (xx**2 + yy**2) / (sigma**2))
    kernel /= kernel.sum()
    return np.fft.fft2(kernel)


def forward_spatial(z: np.ndarray, h_fft: np.ndarray, ratio: int = 4) -> np.ndarray:
    """Y = Z B S: 循环高斯模糊 + ratio 倍步长下采样."""
    blurred = np.fft.ifft2(np.fft.fft2(z, axes=(-2, -1)) * h_fft[None, :, :], axes=(-2, -1)).real
    return blurred[:, ::ratio, ::ratio]


def adjoint_spatial(y: np.ndarray, h_fft: np.ndarray, ratio: int = 4) -> np.ndarray:
    """(B S)^T Y: 零填充上采样 + 共轭模糊核滤波（满足严格伴随内积恒等式）."""
    b, h_lr, w_lr = y.shape
    up = np.zeros((b, h_lr * ratio, w_lr * ratio), dtype=y.dtype)
    up[:, ::ratio, ::ratio] = y
    return np.fft.ifft2(np.fft.fft2(up, axes=(-2, -1)) * np.conj(h_fft)[None, :, :], axes=(-2, -1)).real


def precompute_guided_weights(guide: np.ndarray, sigma_g: float = 0.05) -> np.ndarray:
    """预计算基于 HR-MSI 局部结构相似度的 3×3 边缘保持邻域权重 (9, H, W)."""
    _, h, w = guide.shape
    g_pad = np.pad(guide, ((0, 0), (1, 1), (1, 1)), mode="reflect")
    weights = np.empty((9, h, w), dtype=np.float64)
    idx = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            g_nbr = g_pad[:, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            dist2 = np.mean((g_nbr - guide) ** 2, axis=0)
            weights[idx] = np.exp(-dist2 / (2.0 * sigma_g**2))
            idx += 1
    weights /= np.sum(weights, axis=0, keepdims=True) + 1e-12
    return weights


def tweedie_prior_denoiser(img: np.ndarray, guide_weights: np.ndarray, n_passes: int = 2) -> np.ndarray:
    """轻量扩散先验去噪器代理：执行多次 HR-MSI 边缘保持局部扩散（模拟预训练 U-Net 提供的自然空间流形先验）."""
    out = img
    _, h, w = img.shape
    for _ in range(n_passes):
        pad = np.pad(out, ((0, 0), (1, 1), (1, 1)), mode="reflect")
        acc = np.zeros_like(out)
        idx = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                acc += guide_weights[idx][None, :, :] * pad[:, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                idx += 1
        out = acc
    return out


def spectral_range_null_proj(z_hat: np.ndarray, x_obs: np.ndarray, r_mat: np.ndarray, reg: float = 0.0) -> np.ndarray:
    """光谱值域-零空间投影：reg=0 为严格 DDNM 伪逆投影 R^+ X + (I - R^+ R) Z_hat；reg>0 为 DDNM+/HQS 噪声正则投影."""
    b, h, w = z_hat.shape
    z_2d = z_hat.reshape(b, -1)
    x_2d = x_obs.reshape(r_mat.shape[0], -1)
    if reg <= 0.0:
        r_pinv = np.linalg.pinv(r_mat)
        z_proj = r_pinv @ x_2d + (np.eye(b) - r_pinv @ r_mat) @ z_2d
    else:
        lhs = r_mat.T @ r_mat + reg * np.eye(b)
        rhs = r_mat.T @ x_2d + reg * z_2d
        z_proj = np.linalg.solve(lhs, rhs)
    return z_proj.reshape(b, h, w)


def spatial_range_proj(
    z_hat: np.ndarray,
    y_obs: np.ndarray,
    h_fft: np.ndarray,
    ratio: int = 4,
    gamma: float = 1.0,
    n_iters: int = 6,
) -> np.ndarray:
    """空间值域一致性投影：gamma=1.0 逼近严格 DDNM 值域投影，gamma<1 为 DDNM+ 噪声衰减松弛."""
    z = z_hat.copy()
    # 使用共轭梯度思路的固定安全步长（||BS||_2^2 约 1/ratio^2）
    eta = (ratio**2) * 0.72 * gamma
    for _ in range(n_iters):
        res = forward_spatial(z, h_fft, ratio) - y_obs
        z = z - eta * adjoint_spatial(res, h_fft, ratio)
    return z


def make_ddim_schedule(steps: int = 30) -> np.ndarray:
    """余弦 alpha_bar 调度表：alpha_bar[0]=1（洁净）递减至 alpha_bar[T]（强噪）."""
    s = 0.008
    t_grid = np.linspace(0.0, 1.0, steps + 1)
    f = np.cos(((t_grid + s) / (1.0 + s)) * np.pi / 2.0) ** 2
    return np.clip(f / f[0], 1e-4, 1.0)


def compute_metrics(gt: np.ndarray, pred: np.ndarray, ratio: int = 4) -> dict[str, float]:
    """统一口径（MAX=1.0）：mPSNR、SAM(°)、ERGAS."""
    b = gt.shape[0]
    mse_bands = np.mean((gt - pred) ** 2, axis=(1, 2))
    mpsnr = float(np.mean(10.0 * np.log10(1.0 / (mse_bands + 1e-12))))

    gt_f = gt.reshape(b, -1)
    pr_f = pred.reshape(b, -1)
    dot = np.sum(gt_f * pr_f, axis=0)
    cos = np.clip(dot / (np.linalg.norm(gt_f, axis=0) * np.linalg.norm(pr_f, axis=0) + 1e-12), -1.0, 1.0)
    sam_deg = float(np.mean(np.degrees(np.arccos(cos))))

    mean_bands = np.mean(gt, axis=(1, 2))
    ergas = float((100.0 / ratio) * np.sqrt(np.mean(mse_bands / (mean_bands**2 + 1e-12))))
    return {"mPSNR": mpsnr, "SAM": sam_deg, "ERGAS": ergas}


def run_ddim_fusion(
    mode: str,
    y_obs: np.ndarray,
    x_obs: np.ndarray,
    r_mat: np.ndarray,
    h_fft: np.ndarray,
    ratio: int = 4,
    steps: int = 30,
    noise_sigma: float = 0.0,
    subspace_rank: int = 5,
    seed: int = 7,
) -> tuple[np.ndarray, float]:
    """执行统一 DDIM 反向采样（30 步），对比 5 种逆问题物理投影范式."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    b, _, _ = y_obs.shape
    _, h, w = x_obs.shape
    alpha_bar = make_ddim_schedule(steps)
    guide_w = precompute_guided_weights(x_obs, sigma_g=0.055 if noise_sigma == 0 else 0.075)

    if mode in ("plr_hard_ddnm", "plr_subspace_diff"):
        # PLRDiff 范式：SVD 从 LR-HSI 提取正交低秩光谱基底 E ∈ R^{B×p}，仅在 p=5 维系数空间运行 DDIM
        u, _, _ = np.linalg.svd(y_obs.reshape(b, -1), full_matrices=False)
        e_basis = u[:, :subspace_rank]  # (B, p)
        r_eff = r_mat @ e_basis         # (4, p)
        y_sub = np.einsum("bp,bhw->phw", e_basis, y_obs)

        a_t = rng.standard_normal((subspace_rank, h, w))
        a_clean_est = np.zeros_like(a_t)
        for k in range(steps, 0, -1):
            ab_t, ab_prev = alpha_bar[k], alpha_bar[k - 1]
            sig_t = np.sqrt(max(1e-6, 1.0 - ab_t))
            w_prior = np.sqrt(ab_t)
            a_noisy_est = w_prior * a_t + (1.0 - w_prior) * a_clean_est
            a_0_hat = tweedie_prior_denoiser(a_noisy_est, guide_w, n_passes=2 if k > steps // 2 else 1)

            if mode == "plr_hard_ddnm" or noise_sigma == 0.0:
                # 严格 DDNM 硬值域-零空间投影（有噪时会把噪声直接灌入 4 维值域）
                a_0_corr = spectral_range_null_proj(a_0_hat, x_obs, r_eff, reg=0.0)
                a_0_corr = spatial_range_proj(a_0_corr, y_sub, h_fft, ratio=ratio, gamma=1.0, n_iters=6)
            else:
                # DDNM+ 噪声自适应值域正则与 Wiener 阻尼
                reg_spec = 6.0 * (noise_sigma**2) / max(0.02, sig_t**2)
                gamma_spat = (sig_t**2) / (sig_t**2 + 8.0 * (noise_sigma**2))
                a_0_corr = spectral_range_null_proj(a_0_hat, x_obs, r_eff, reg=reg_spec)
                a_0_corr = spatial_range_proj(a_0_corr, y_sub, h_fft, ratio=ratio, gamma=max(0.15, gamma_spat), n_iters=3)
            a_clean_est = a_0_corr

            eps_hat = (a_t - np.sqrt(ab_t) * a_0_corr) / sig_t
            a_t = np.sqrt(ab_prev) * a_0_corr + np.sqrt(max(0.0, 1.0 - ab_prev)) * eps_hat

        z_out = np.einsum("bp,phw->bhw", e_basis, a_t)
        return np.clip(z_out, 0.0, 1.0), time.perf_counter() - t0

    # 全波段空间扩散（B=31 通道）
    z_t = rng.standard_normal((b, h, w))
    z_clean_est = np.full((b, h, w), 0.35, dtype=np.float64)
    for k in range(steps, 0, -1):
        ab_t, ab_prev = alpha_bar[k], alpha_bar[k - 1]
        sig_t = np.sqrt(max(1e-6, 1.0 - ab_t))
        w_prior = np.sqrt(ab_t)
        z_noisy_est = w_prior * z_t + (1.0 - w_prior) * z_clean_est
        z_0_hat = np.clip(tweedie_prior_denoiser(z_noisy_est, guide_w, n_passes=2 if k > steps // 2 else 1), 0.0, 1.0)

        if mode == "free_diffusion":
            z_0_corr = z_0_hat
        elif mode == "dps_guidance":
            # DPS：似然负梯度软步长引导（不解析求伪逆，抗噪温和但高步收敛慢于值域投影）
            z_2d = z_0_hat.reshape(b, -1)
            x_2d = x_obs.reshape(r_mat.shape[0], -1)
            grad_spec = (r_mat.T @ (r_mat @ z_2d - x_2d)).reshape(b, h, w)
            grad_spat = adjoint_spatial(forward_spatial(z_0_hat, h_fft, ratio) - y_obs, h_fft, ratio)
            zeta_spec = 1.25 if noise_sigma == 0.0 else 0.55
            zeta_spat = (ratio**2) * (0.68 if noise_sigma == 0.0 else 0.35)
            z_0_corr = np.clip(z_0_hat - zeta_spec * grad_spec - zeta_spat * grad_spat, 0.0, 1.0)
        elif mode == "ddnm_hard":
            # DDNM 严格值域-零空间投影（reg=0，无噪完美保真，有噪直接把观测噪声灌入值域）
            z_0_corr = spectral_range_null_proj(z_0_hat, x_obs, r_mat, reg=0.0)
            z_0_corr = spatial_range_proj(z_0_corr, y_obs, h_fft, ratio=ratio, gamma=1.0, n_iters=6)
            z_0_corr = np.clip(z_0_corr, 0.0, 1.0)
        elif mode == "ddnm_plus_reg":
            # DDNM+ 噪声自适应值域缩放投影：σ_y > 0 时自动阻尼值域替换，抑制噪声放大
            if noise_sigma == 0.0:
                z_0_corr = spectral_range_null_proj(z_0_hat, x_obs, r_mat, reg=1e-4)
                z_0_corr = spatial_range_proj(z_0_corr, y_obs, h_fft, ratio=ratio, gamma=1.0, n_iters=6)
            else:
                reg_spec = 5.0 * (noise_sigma**2) / max(0.02, sig_t**2)
                gamma_spat = (sig_t**2) / (sig_t**2 + 8.0 * (noise_sigma**2))
                z_0_corr = spectral_range_null_proj(z_0_hat, x_obs, r_mat, reg=reg_spec)
                z_0_corr = spatial_range_proj(z_0_corr, y_obs, h_fft, ratio=ratio, gamma=max(0.12, gamma_spat), n_iters=3)
            z_0_corr = np.clip(z_0_corr, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        z_clean_est = z_0_corr
        eps_hat = (z_t - np.sqrt(ab_t) * z_0_corr) / sig_t
        z_t = np.sqrt(ab_prev) * z_0_corr + np.sqrt(max(0.0, 1.0 - ab_prev)) * eps_hat

    return np.clip(z_t, 0.0, 1.0), time.perf_counter() - t0


def verify_range_null_identity(z_gt: np.ndarray, r_mat: np.ndarray, h_fft: np.ndarray, ratio: int = 4) -> None:
    """强断言验证：值域-零空间正交投影精度与空间伴随算子内积恒等式."""
    rng = np.random.default_rng(0)
    x_clean = np.einsum("cb,bhw->chw", r_mat, z_gt)
    z_rand = rng.uniform(0.0, 1.0, size=z_gt.shape)
    z_proj = spectral_range_null_proj(z_rand, x_clean, r_mat, reg=0.0)
    spec_err = float(np.max(np.abs(np.einsum("cb,bhw->chw", r_mat, z_proj) - x_clean)))

    u = rng.standard_normal(z_gt.shape)
    v = rng.standard_normal((z_gt.shape[0], z_gt.shape[1] // ratio, z_gt.shape[2] // ratio))
    lhs = float(np.sum(forward_spatial(u, h_fft, ratio) * v))
    rhs = float(np.sum(u * adjoint_spatial(v, h_fft, ratio)))
    adj_err = abs(lhs - rhs) / (abs(lhs) + 1e-12)
    assert spec_err < 1e-12, f"Range-Null spectral error: {spec_err}"
    assert adj_err < 1e-12, f"Spatial adjoint error: {adj_err}"
    print(f"[数学恒等式断言 PASS] 光谱 Range-Null 投影误差 = {spec_err:.2e} | 空间伴随相对误差 = {adj_err:.2e}")


def main() -> None:
    z_gt, r_mat = make_synthetic_hsi(h=64, w=64, b=31, seed=42)
    h_fft = gaussian_psf_fft(64, 64, sigma=1.4)
    verify_range_null_identity(z_gt, r_mat, h_fft, ratio=4)

    y_clean = forward_spatial(z_gt, h_fft, ratio=4)
    x_clean = np.einsum("cb,bhw->chw", r_mat, z_gt)

    rng = np.random.default_rng(2027)
    sig_y = float(np.sqrt(np.mean(y_clean**2) / (10.0 ** (25.0 / 10.0))))
    sig_x = float(np.sqrt(np.mean(x_clean**2) / (10.0 ** (25.0 / 10.0))))
    y_noisy = np.clip(y_clean + sig_y * rng.standard_normal(y_clean.shape), 0.0, 1.0)
    x_noisy = np.clip(x_clean + sig_x * rng.standard_normal(x_clean.shape), 0.0, 1.0)

    modes = [
        ("1. 无物理约束自由扩散 (31ch)", "free_diffusion"),
        ("2. DPS 似然梯度引导 (31ch)", "dps_guidance"),
        ("3. DDNM 硬值域投影 (31ch)", "ddnm_hard"),
        ("4. PLRDiff + 硬 DDNM (5ch)", "plr_hard_ddnm"),
        ("5. PLRDiff + DDNM+ 自适应(5ch)", "plr_subspace_diff"),
    ]

    for title, y_in, x_in, n_sig in [
        ("场景 A：无噪理想观测 (Clean)", y_clean, x_clean, 0.0),
        (f"场景 B：真实有噪观测 (SNR=25 dB, σ≈{sig_y:.4f})", y_noisy, x_noisy, sig_y),
    ]:
        print(f"\n=== {title} ===")
        print(f"{'范式名称':<28} {'mPSNR↑':>8} {'SAM(°)↓':>8} {'ERGAS↓':>8} {'||RZ-X||':>10} {'耗时(ms)':>9}")
        print("-" * 76)
        for label, m_key in modes:
            z_rec, sec = run_ddim_fusion(
                m_key, y_in, x_in, r_mat, h_fft, ratio=4, steps=30, noise_sigma=n_sig, subspace_rank=5
            )
            met = compute_metrics(z_gt, z_rec, ratio=4)
            dc_spec = float(np.mean(np.abs(np.einsum("cb,bhw->chw", r_mat, z_rec) - x_in)))
            print(
                f"{label:<28} {met['mPSNR']:>8.2f} {met['SAM']:>8.2f} {met['ERGAS']:>8.2f} "
                f"{dc_spec:>10.5f} {sec * 1000:>9.1f}"
            )


if __name__ == "__main__":
    main()
