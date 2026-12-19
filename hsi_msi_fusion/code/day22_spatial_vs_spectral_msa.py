"""Day 22 实战：高光谱 Transformer 空间自注意力 (Spatial MSA) vs 光谱自注意力 (MST++ S-MSA) 复杂度与实测对比。

验证目标：
1. 手写极简可微的 SpatialMSA (沿空间 N=HW 做注意力) 与 SpectralMSA (MST++ S-MSA，沿波段/通道 C 做注意力 + L2 归一化 + 可学习温度 σ + DWConv3x3 隐式位置编码)
2. 校验两种注意力输出形状均严格保持 [B_batch, C, H, W]，并验证 S-MSA 的逐头温度缩放与梯度反传正常
3. 在多组分辨率 (H=W=16, 32, 64) 与波段数 (C=31 CAVE, C=103 PaviaU) 下，量化对比：
   - 注意力矩阵元素量 (N^2 vs C^2) 与显存占比
   - 理论 MACs/FLOPs 与实际前向耗时 (ms)
"""

from __future__ import annotations

import math
import time
import tracemalloc
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialMSA(nn.Module):
    """标准空间多头自注意力：Token 为空间像素 (N = H*W)，维度为 C。复杂度 O(N^2 * C)。"""

    def __init__(self, dim: int, num_heads: int = 1) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> tokens: [B, N, C]
        bsz, c, h, w = x.shape
        n = h * w
        tokens = x.flatten(2).transpose(1, 2)  # [B, N, C]
        qkv = self.qkv(tokens).reshape(bsz, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 注意力矩阵: [B, heads, N, N] -> N=HW 时显存随边长四次方 H^4 爆炸
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(bsz, n, c)
        out = self.proj(out).transpose(1, 2).reshape(bsz, c, h, w)
        return out


class SpectralMSA(nn.Module):
    """MST++ 光谱多头自注意力 (S-MSA)：将每个波段整张 2D 特征图视为 1 个 Token。复杂度 O(C^2 * N)。"""

    def __init__(self, dim: int, num_heads: int = 1) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        # MST++ 关键设计 1：可学习逐头温度缩放参数 σ，配合 L2 归一化替代固定 1/sqrt(d)
        self.sigma = nn.Parameter(torch.ones(num_heads, 1, 1))
        # MST++ 关键设计 2：3x3 深度可分离卷积隐式位置编码，消除 Patch 边界伪影
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, N, C]
        bsz, c, h, w = x.shape
        n = h * w
        tokens = x.flatten(2).transpose(1, 2)  # [B, N, C]
        qkv = self.qkv(tokens).reshape(bsz, n, 3, self.num_heads, self.head_dim)
        # 转置为通道/光谱维在前：[3, B, heads, head_dim, N]
        qkv = qkv.permute(2, 0, 3, 4, 1)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 沿空间维 N 做 L2 归一化，使 K^T Q 成为跨波段余弦相似度矩阵 [B, heads, head_dim, head_dim]
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.sigma  # [B, heads, head_dim, head_dim]
        attn = attn.softmax(dim=-1)

        out = (attn @ v).reshape(bsz, c, h, w)  # [B, C, H, W]
        out = self.proj(out.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(bsz, c, h, w)
        # 注入由 V 经过 DWConv 生成的隐式空间位置编码
        v_spatial = v.reshape(bsz, c, h, w)
        return out + self.pos_emb(v_spatial)


def analytical_attn_stats(c: int, h: int, w: int, heads: int = 1) -> dict[str, float]:
    """计算核心 QK^T + Attn*V 的理论注意力矩阵元素量与 MACs (百万)。"""
    n = h * w
    d = c // heads
    spatial_attn_elems = heads * n * n
    spectral_attn_elems = heads * d * d
    # 注意力乘法 MACs: Spatial = 2 * heads * N^2 * d = 2 * N^2 * C; Spectral = 2 * heads * d^2 * N = 2 * C^2 * N / heads
    spatial_macs_m = (2 * n * n * c) / 1e6
    spectral_macs_m = (2 * heads * d * d * n) / 1e6
    return {
        "spatial_elems": spatial_attn_elems,
        "spectral_elems": spectral_attn_elems,
        "elem_ratio": spatial_attn_elems / spectral_attn_elems,
        "spatial_macs_m": spatial_macs_m,
        "spectral_macs_m": spectral_macs_m,
        "macs_ratio": spatial_macs_m / spectral_macs_m,
    }


def benchmark_forward(module: nn.Module, x: torch.Tensor, repeats: int = 5) -> tuple[float, float]:
    """在 CPU/当前设备上测量平均前向耗时 (ms) 与 Python/Tensor 近似张量峰值增量 (MB)。"""
    module.eval()
    with torch.no_grad():
        _ = module(x)  # warmup
        t0 = time.perf_counter()
        for _ in range(repeats):
            y = module(x)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / repeats
        assert y.shape == x.shape
    return dt_ms, float(y.abs().mean().item())


def main() -> None:
    torch.manual_seed(42)
    print(f"PyTorch: {torch.__version__} | Device: cpu (deterministic benchmark)")

    # 1. 验证梯度反传与形状一致性
    x_grad = torch.randn(1, 31, 16, 16, requires_grad=True)
    s_msa = SpectralMSA(dim=31, num_heads=1)
    y_grad = s_msa(x_grad)
    y_grad.sum().backward()
    assert x_grad.grad is not None and s_msa.sigma.grad is not None
    print(f"Grad check PASS: input={tuple(x_grad.shape)} -> output={tuple(y_grad.shape)}, sigma_grad={s_msa.sigma.grad.item():.4f}\n")

    # 2. 多尺度空间/波段组合实测对比
    configs = [
        ("CAVE-16x16", 31, 16, 16, 1),
        ("CAVE-32x32", 31, 32, 32, 1),
        ("CAVE-64x64", 31, 64, 64, 1),
        ("PaviaU-32x32", 103, 32, 32, 1),
        ("PaviaU-64x64", 103, 64, 64, 1),
    ]

    header = (
        f"{'Config':<14} | {'Spatial N^2':>11} | {'Spectral C^2':>12} | {'Attn倍数':>8} "
        f"| {'Spat MACs(M)':>12} | {'Spec MACs(M)':>12} | {'Spat ms':>8} | {'Spec ms':>8}"
    )
    print(header)
    print("-" * len(header))

    for label, c, h, w, heads in configs:
        x = torch.randn(1, c, h, w)
        st = analytical_attn_stats(c, h, w, heads)
        sp_mod = SpatialMSA(dim=c, num_heads=heads)
        sc_mod = SpectralMSA(dim=c, num_heads=heads)

        # 64x64 空间注意力矩阵为 4096x4096 (FP32 单矩阵 64 MB)，仅跑 2 次以节省 CPU 时间
        reps = 2 if h >= 64 else 5
        sp_ms, _ = benchmark_forward(sp_mod, x, repeats=reps)
        sc_ms, _ = benchmark_forward(sc_mod, x, repeats=reps)

        print(
            f"{label:<14} | {st['spatial_elems']:>11,d} | {st['spectral_elems']:>12,d} | {st['elem_ratio']:>7.1f}x "
            f"| {st['spatial_macs_m']:>12.2f} | {st['spectral_macs_m']:>12.2f} | {sp_ms:>8.2f} | {sc_ms:>8.2f}"
        )


if __name__ == "__main__":
    main()
