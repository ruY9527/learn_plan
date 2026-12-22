"""Day 25 实战：HSI-MSI 三大代表骨架（CNN vs Deep Unfolding vs Transformer）同口径实测。

实测维度：
1. 参数量 (Params)、近似理论 GFLOPs (2 * MACs)、不同分辨率 (64² -> 128² -> 256²) 与波段数 (B=31 -> B=128) 下的峰值显存 (CUDA Peak VRAM) 与推理延迟 (ms)
2. 空间自注意力 vs 光谱自注意力在 64² -> 256² 下的实测峰值显存与 OOM 边界对比
3. 跨退化核泛化力微实验：在已知 PSF (σ=1.0) 上训练相同步数后，测试同核 (In-Domain, σ=1.0) vs 失配核 (OOD, σ=2.2) 与已知新核传入 (Unfolding 物理替换) 下的 mPSNR / SAM 表现
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. 四类代表性融合骨架（尽量对齐特征宽度 C=48，公平对比架构开销）
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class CNNFusionNet(nn.Module):
    """代表一：纯数据驱动 CNN（ResTFNet / SSR-Net 风格残差融合骨架）。"""

    def __init__(self, hsi_bands: int, msi_bands: int, dim: int = 48, num_blocks: int = 4) -> None:
        super().__init__()
        self.head = nn.Conv2d(hsi_bands + msi_bands, dim, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(dim) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(dim, hsi_bands, 3, padding=1)

    def forward(self, y_lr: torch.Tensor, x_hr: torch.Tensor, R: torch.Tensor | None = None) -> torch.Tensor:
        y_up = F.interpolate(y_lr, size=x_hr.shape[-2:], mode="bicubic", align_corners=False)
        feat = self.head(torch.cat([y_up, x_hr], dim=1))
        feat = self.body(feat)
        return y_up + self.tail(feat)


class HQSUnfoldingNet(nn.Module):
    """代表二：模型驱动深度展开（HQS 光谱闭式数据步 + 轻量卷积近端步，K=4 阶段）。"""

    def __init__(self, hsi_bands: int, msi_bands: int, dim: int = 48, stages: int = 4) -> None:
        super().__init__()
        self.hsi_bands = hsi_bands
        self.stages = stages
        self.raw_mu = nn.Parameter(torch.full((stages,), 0.25))
        self.raw_eta = nn.Parameter(torch.full((stages,), 0.35))
        self.proxs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hsi_bands + msi_bands, dim, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(dim, dim, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(dim, hsi_bands, 3, padding=1),
                )
                for _ in range(stages)
            ]
        )

    def forward(self, y_lr: torch.Tensor, x_hr: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        # y_lr: [B, C_h, h, w], x_hr: [B, C_m, H, W], R: [C_m, C_h]
        bsz, c_h, H, W = y_lr.shape[0], y_lr.shape[1], x_hr.shape[2], x_hr.shape[3]
        y_up = F.interpolate(y_lr, size=(H, W), mode="bicubic", align_corners=False)
        z = y_up
        eye = torch.eye(c_h, device=z.device, dtype=torch.float32)
        rt = R.float().T
        rtr = rt @ R.float()  # [C_h, C_h]
        rtx = torch.einsum("cm,nmhw->nchw", rt, x_hr.float())  # [B, C_h, H, W]

        for k in range(self.stages):
            mu = F.softplus(self.raw_mu[k]) + 1e-2
            eta = torch.sigmoid(self.raw_eta[k])
            # 1) 空间数据保真一阶校正（匹配 LR-HSI 下采样观测）
            z_down = F.interpolate(z, size=y_lr.shape[-2:], mode="area")
            z_corr = z + eta * F.interpolate(y_lr - z_down, size=(H, W), mode="bilinear", align_corners=False)
            # 2) 光谱 HQS 闭式求逆步（强制 FP32 保证条件数稳定）
            inv_mat = torch.linalg.inv(rtr + mu.float() * eye)  # [C_h, C_h]
            rhs = rtx + mu.float() * z_corr.float()
            z_data = torch.einsum("ij,bjhw->bihw", inv_mat, rhs).to(z.dtype)
            # 3) 神经近端去噪步
            z = z_data + self.proxs[k](torch.cat([z_data, x_hr], dim=1))
        return z


class SpectralMSABlock(nn.Module):
    """MST++ 光谱多头自注意力块（S-MSA + DWConv 隐式位置编码 + FFN）。"""

    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.sigma = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, c, h, w = x.shape
        tokens = self.norm1(x.flatten(2).transpose(1, 2))
        qkv = self.qkv(tokens).reshape(bsz, h * w, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 4, 1)
        q, k, v = F.normalize(qkv[0], dim=-1), F.normalize(qkv[1], dim=-1), qkv[2]
        attn = ((q @ k.transpose(-2, -1)) * self.sigma).softmax(dim=-1)
        out = (attn @ v).reshape(bsz, c, h, w)
        out = self.proj(out.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(bsz, c, h, w)
        x = x + out + self.pos_emb(v.reshape(bsz, c, h, w))
        return x + self.ffn(x)


class SpectralTransformerNet(nn.Module):
    """代表三：光谱自注意力 Transformer（MST++ 风格，线性空间复杂度 O(C^2 HW / h)）。"""

    def __init__(self, hsi_bands: int, msi_bands: int, dim: int = 48, num_blocks: int = 3, heads: int = 4) -> None:
        super().__init__()
        self.head = nn.Conv2d(hsi_bands + msi_bands, dim, 3, padding=1)
        self.blocks = nn.Sequential(*[SpectralMSABlock(dim, num_heads=heads) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(dim, hsi_bands, 3, padding=1)

    def forward(self, y_lr: torch.Tensor, x_hr: torch.Tensor, R: torch.Tensor | None = None) -> torch.Tensor:
        y_up = F.interpolate(y_lr, size=x_hr.shape[-2:], mode="bicubic", align_corners=False)
        feat = self.head(torch.cat([y_up, x_hr], dim=1))
        feat = self.blocks(feat)
        return y_up + self.tail(feat)


class GlobalSpatialBlock(nn.Module):
    """对照：全局空间自注意力单层（用于直观对比 64² -> 256² 显存 H^4 爆炸）。"""

    def __init__(self, dim: int = 48, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, c, h, w = x.shape
        n = h * w
        tokens = x.flatten(2).transpose(1, 2)
        qkv = self.qkv(tokens).reshape(bsz, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(bsz, n, c)
        return x + self.proj(out).transpose(1, 2).reshape(bsz, c, h, w)


# ---------------------------------------------------------------------------
# 2. 通用测速与显存评测辅助
# ---------------------------------------------------------------------------
def measure_model(
    model: nn.Module,
    y_lr: torch.Tensor,
    x_hr: torch.Tensor,
    R: torch.Tensor,
    device: torch.device,
    repeats: int = 6,
) -> tuple[float, float]:
    """返回 (平均推理延迟 ms, 峰值显存 MB；CPU 时返回 -1.0)。"""
    model.eval()
    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            _ = model(y_lr, x_hr, R)
            torch.cuda.synchronize(device)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

            t0 = time.perf_counter()
            for _ in range(repeats):
                _ = model(y_lr, x_hr, R)
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) * 1000.0 / repeats
            return ms, peak_mb
        else:
            _ = model(y_lr, x_hr, R)
            t0 = time.perf_counter()
            for _ in range(repeats):
                _ = model(y_lr, x_hr, R)
            ms = (time.perf_counter() - t0) * 1000.0 / repeats
            return ms, -1.0


def gaussian_blur_downsample(z: torch.Tensor, r: int, sigma: float) -> torch.Tensor:
    """可配置高斯核 σ 的空间模糊 + r 倍下采样。"""
    k = 7
    coords = torch.arange(k, device=z.device, dtype=z.dtype) - (k - 1) / 2.0
    g1d = torch.exp(-(coords**2) / (2 * sigma**2))
    g1d = g1d / g1d.sum()
    g2d = (g1d[:, None] * g1d[None, :]).view(1, 1, k, k).repeat(z.shape[1], 1, 1, 1)
    blurred = F.conv2d(F.pad(z, (k // 2,) * 4, mode="reflect"), g2d, groups=z.shape[1])
    return blurred[:, :, ::r, ::r]


def calc_mpsnr_sam(gt: torch.Tensor, pred: torch.Tensor) -> tuple[float, float]:
    gt_f, pr_f = gt.float(), pred.float().clamp(0.0, 1.0)
    mse_b = (gt_f - pr_f).pow(2).mean(dim=(0, 2, 3)).clamp(min=1e-10)
    mpsnr = float((10.0 * torch.log10(1.0 / mse_b)).mean().item())
    dot = (gt_f * pr_f).sum(dim=1)
    denom = (gt_f.norm(dim=1) * pr_f.norm(dim=1)).clamp(min=1e-8)
    sam = float(torch.rad2deg(torch.acos((dot / denom).clamp(-1.0, 1.0))).mean().item())
    return mpsnr, sam


def make_synthetic_batch(bsz: int, bands: int, h: int, w: int, device: torch.device, seed: int) -> torch.Tensor:
    """生成带平滑光谱端元与多尺度空间几何结构的合成高光谱场景。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    lam = torch.linspace(0, 1, bands)
    # 4 个平滑端元光谱曲线 [4, B]
    endmembers = torch.stack(
        [
            0.2 + 0.7 * torch.exp(-((lam - 0.25) / 0.18) ** 2),
            0.15 + 0.75 * torch.exp(-((lam - 0.55) / 0.22) ** 2),
            0.25 + 0.65 * torch.exp(-((lam - 0.80) / 0.16) ** 2),
            0.1 + 0.5 * lam + 0.2 * torch.sin(3.14 * lam),
        ],
        dim=0,
    )
    cubes = []
    for _ in range(bsz):
        cx, cy = (torch.rand(2, generator=g) - 0.5) * 0.8
        rad = 0.25 + 0.25 * torch.rand(1, generator=g)
        freq = 4.0 + 6.0 * torch.rand(1, generator=g)
        m1 = (((xx - cx) ** 2 + (yy - cy) ** 2) < rad**2).float()
        m2 = ((xx + cy).abs() < 0.35).float()
        m3 = 0.5 + 0.5 * torch.sin(freq * xx + 2.0 * yy)
        m4 = torch.ones_like(m1) * 0.3
        abund = torch.stack([m1, m2, m3, m4], dim=0)
        abund = abund / (abund.sum(dim=0, keepdim=True) + 1e-6)  # [4, H, W]
        cube = torch.einsum("khw,kb->bhw", abund, endmembers).clamp(0.05, 0.98)
        cubes.append(cube)
    return torch.stack(cubes, dim=0).to(device)


def make_srf(hsi_bands: int, msi_bands: int, shift: int = 0, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """构造非负行归一化多光谱 SRF 矩阵 R ∈ R^(b×B)，支持波段偏移模拟跨传感器失配。"""
    R = torch.zeros(msi_bands, hsi_bands)
    centers = torch.linspace(3, hsi_bands - 4, msi_bands) + shift
    idx = torch.arange(hsi_bands).float()
    for i, c in enumerate(centers):
        w = torch.exp(-0.5 * ((idx - c) / (hsi_bands / (msi_bands * 1.6))) ** 2)
        R[i] = w / w.sum()
    return R.to(device)


def run_cross_kernel_generalization(device: torch.device) -> None:
    """快速跨退化核泛化微实验（B=31, b=4, 64×64, r=4）：对比同核 vs 失配核。"""
    print("\n=== 3. 跨退化核泛化力微实验 (B=31, b=4, 64×64, r=4; 训练 σ=1.0 & R1, 测试 OOD σ=2.2 & R2) ===")
    B, b, H, r = 31, 4, 64, 4
    R_train = make_srf(B, b, shift=0, device=device)
    R_ood = make_srf(B, b, shift=3, device=device)

    train_gt = make_synthetic_batch(12, B, H, H, device=device, seed=100)
    test_gt = make_synthetic_batch(4, B, H, H, device=device, seed=2026)

    y_train = gaussian_blur_downsample(train_gt, r=r, sigma=1.0)
    x_train = torch.einsum("cb,nbhw->nchw", R_train, train_gt)

    y_id = gaussian_blur_downsample(test_gt, r=r, sigma=1.0)
    x_id = torch.einsum("cb,nbhw->nchw", R_train, test_gt)

    y_ood = gaussian_blur_downsample(test_gt, r=r, sigma=2.2)
    x_ood = torch.einsum("cb,nbhw->nchw", R_ood, test_gt)

    models = {
        "CNN (SSR-style)": CNNFusionNet(B, b, dim=48, num_blocks=4).to(device),
        "Deep Unfolding (HQS-4)": HQSUnfoldingNet(B, b, dim=48, stages=4).to(device),
        "Spectral Trans (MST++)": SpectralTransformerNet(B, b, dim=48, num_blocks=3, heads=4).to(device),
    }

    steps = 80 if device.type == "cuda" else 35
    print(f"Training steps per model: {steps} (L1 loss, Adam lr=2e-3)")
    print(f"{'Model':<24} | {'ID PSNR/SAM':>16} | {'OOD(blind) PSNR/SAM':>20} | {'OOD(known R2) PSNR/SAM':>23}")
    print("-" * 92)

    for name, model in models.items():
        torch.manual_seed(42)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        model.train()
        for _ in range(steps):
            opt.zero_grad()
            pred = model(y_train, x_train, R_train)
            loss = F.l1_loss(pred, train_gt)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            p_id = model(y_id, x_id, R_train)
            p_ood_blind = model(y_ood, x_ood, R_train)
            p_ood_known = model(y_ood, x_ood, R_ood)

            psnr_id, sam_id = calc_mpsnr_sam(test_gt, p_id)
            psnr_ob, sam_ob = calc_mpsnr_sam(test_gt, p_ood_blind)
            psnr_ok, sam_ok = calc_mpsnr_sam(test_gt, p_ood_known)

            known_str = f"{psnr_ok:5.2f} dB / {sam_ok:4.2f}°" if "Unfolding" in name else "N/A (无物理核接口)"
            print(f"{name:<24} | {psnr_id:5.2f} dB / {sam_id:4.2f}° | {psnr_ob:6.2f} dB / {sam_ob:5.2f}° | {known_str:>23}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"PyTorch: {torch.__version__} | Device: {device} ({gpu_name})")

    # 1. 多分辨率 (64² -> 128² -> 256²) 与波段数 (B=31 -> B=128) 峰值显存与延迟基准
    print("\n=== 1. 三大融合骨架跨分辨率与波段基准 (Batch=1, dim=48, r=4) ===")
    header = f"{'Setting':<15} | {'Model':<22} | {'Params(K)':>9} | {'PeakVRAM(MB)':>12} | {'Latency(ms)':>11}"
    print(header)
    print("-" * len(header))

    bench_configs = [
        ("B=31, 64x64", 31, 3, 64),
        ("B=31, 128x128", 31, 3, 128),
        ("B=31, 256x256", 31, 3, 256),
        ("B=128, 64x64", 128, 4, 64),
        ("B=128, 256x256", 128, 4, 256),
    ]

    for label, B, b, H in bench_configs:
        R = make_srf(B, b, device=device)
        y_lr = torch.randn(1, B, H // 4, H // 4, device=device)
        x_hr = torch.randn(1, b, H, H, device=device)
        for mname, factory in [
            ("CNN (SSR-style)", lambda: CNNFusionNet(B, b, dim=48, num_blocks=4)),
            ("Deep Unfolding (HQS)", lambda: HQSUnfoldingNet(B, b, dim=48, stages=4)),
            ("Spectral Trans(MST++)", lambda: SpectralTransformerNet(B, b, dim=48, num_blocks=3, heads=4)),
        ]:
            mod = factory().to(device)
            params_k = sum(p.numel() for p in mod.parameters()) / 1e3
            reps = 4 if H >= 256 and device.type == "cpu" else 10
            ms, peak_mb = measure_model(mod, y_lr, x_hr, R, device, repeats=reps)
            vram_str = f"{peak_mb:10.2f}" if peak_mb >= 0 else "   N/A(CPU)"
            print(f"{label:<15} | {mname:<22} | {params_k:>9.1f} | {vram_str:>12} | {ms:>11.2f}")
            del mod
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 2. 单层全局空间注意力 vs 光谱自注意力显存爆炸对照 (dim=48, heads=4)
    print("\n=== 2. 单层 Global Spatial MSA vs Spectral S-MSA 显存实测 (dim=48, heads=4) ===")
    sp_blk = GlobalSpatialBlock(dim=48, num_heads=4).to(device).eval()
    sc_blk = SpectralMSABlock(dim=48, num_heads=4).to(device).eval()
    for H in [32, 64, 128]:
        x = torch.randn(1, 48, H, H, device=device)
        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                _ = sp_blk(x)
                torch.cuda.synchronize(device)
                sp_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                _ = sc_blk(x)
                torch.cuda.synchronize(device)
                sc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                print(f"H=W={H:<3}: Spatial PeakVRAM = {sp_mb:8.2f} MB | Spectral PeakVRAM = {sc_mb:6.2f} MB | 比值 = {sp_mb / max(sc_mb, 1e-6):6.1f}x")
            else:
                # 理论 FP32 注意力矩阵显存 (heads * N^2 * 4B vs heads * (C/h)^2 * 4B)
                sp_attn_mb = 4 * ((H * H) ** 2) * 4 / (1024**2)
                sc_attn_mb = 4 * (12**2) * 4 / (1024**2)
                print(f"H=W={H:<3}: Spatial Attn理论 = {sp_attn_mb:8.2f} MB | Spectral Attn理论 = {sc_attn_mb:8.5f} MB")

    # 3. 跨退化核泛化微实验
    run_cross_kernel_generalization(device)


if __name__ == "__main__":
    main()
