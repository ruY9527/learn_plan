"""Day 23 实战：跨模态交叉注意力（HR-MSI 作 Query 引导 LR-HSI）、移位窗口注意力（Shifted Window）与 CNN-Transformer 混合分支验证。

验证目标：
1. 实现标准局部窗口跨模态交叉注意力 CrossModalWindowAttn（支持 shift_size=0 与 shift_size=M//2 循环移位 + 边界防泄漏 Mask）
2. 对比三种跨模态交互范式在「边缘保持度（高对比度阶跃信号测试）」上的差异：
   - 方向 A（推荐）：HR-MSI 产生 Q，LR-HSI 产生 K, V（用清晰空间结构去检索匹配的光谱特征）
   - 方向 B（反向）：LR-HSI 产生 Q，HR-HSI 产生 K, V（模糊查询导致边缘权重扩散）
3. 验证非移位窗口（No-Shift）在窗口接缝处的块边界割裂误差，以及引入 Shifted Window（移位窗口）后的跨窗口信息流通
4. 实测不同窗口大小 M (4, 8, 16) 与全局交叉注意力在 64×64, C=64 下的理论 MACs、注意力矩阵元素量与 CPU 前向耗时
"""

from __future__ import annotations

import time
import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """[B, H, W, C] -> [B * num_windows, M*M, C]"""
    bsz, h, w, c = x.shape
    m = window_size
    x = x.view(bsz, h // m, m, w // m, m, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, m * m, c)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    """[B * num_windows, M*M, C] -> [B, H, W, C]"""
    m = window_size
    bsz = int(windows.shape[0] / (h * w / m / m))
    x = windows.view(bsz, h // m, w // m, m, m, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(bsz, h, w, -1)
    return x


def build_shifted_window_mask(h: int, w: int, window_size: int, shift_size: int, device: torch.device) -> torch.Tensor:
    """构造 Swin 风格循环移位防跨边界泄漏注意力掩码，形状 [num_windows, M*M, M*M]。"""
    img_mask = torch.zeros((1, h, w, 1), device=device)
    h_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
    w_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
    cnt = 0
    for hs in h_slices:
        for ws in w_slices:
            img_mask[:, hs, ws, :] = cnt
            cnt += 1
    mask_windows = window_partition(img_mask, window_size).squeeze(-1)  # [num_win, M*M]
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)    # [num_win, M*M, M*M]
    return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)


class CrossModalWindowAttn(nn.Module):
    """跨模态局部/移位窗口交叉注意力：q_src 提供 Query，kv_src 提供 Key/Value。"""

    def __init__(self, dim: int, window_size: int = 8, num_heads: int = 4, shift_size: int = 0) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.shift_size = shift_size

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, q_src: torch.Tensor, kv_src: torch.Tensor) -> torch.Tensor:
        # 输入均为 [B, C, H, W]
        bsz, c, h, w = q_src.shape
        m = self.window_size
        assert h % m == 0 and w % m == 0, "H, W 必须能被 window_size 整除（工程中需先 Pad）"

        q_feat = q_src.permute(0, 2, 3, 1)    # [B, H, W, C]
        kv_feat = kv_src.permute(0, 2, 3, 1)  # [B, H, W, C]

        if self.shift_size > 0:
            q_feat = torch.roll(q_feat, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            kv_feat = torch.roll(kv_feat, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = build_shifted_window_mask(h, w, m, self.shift_size, q_src.device)
        else:
            attn_mask = None

        q_win = window_partition(q_feat, m)    # [B*nW, M^2, C]
        kv_win = window_partition(kv_feat, m)  # [B*nW, M^2, C]

        nw_b, n_tok, _ = q_win.shape
        q = self.q_proj(q_win).reshape(nw_b, n_tok, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv_proj(kv_win).reshape(nw_b, n_tok, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # [B*nW, heads, M^2, head_dim]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B*nW, heads, M^2, M^2]
        if attn_mask is not None:
            num_win = attn_mask.shape[0]
            attn = attn.view(bsz, num_win, self.num_heads, n_tok, n_tok)
            attn = attn + attn_mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(-1, self.num_heads, n_tok, n_tok)

        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(nw_b, n_tok, c)
        out = self.out_proj(out)

        out = window_reverse(out, m, h, w)  # [B, H, W, C]
        if self.shift_size > 0:
            out = torch.roll(out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        return out.permute(0, 3, 1, 2).contiguous()


class HybridCNNTransformerBlock(nn.Module):
    """Interactformer 风格双分支混合块：CNN 局部边缘分支 + 窗口跨模态交叉注意力分支。"""

    def __init__(self, dim: int, window_size: int = 8, num_heads: int = 4, shift_size: int = 0) -> None:
        super().__init__()
        self.local_cnn = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, groups=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
        )
        self.cross_attn = CrossModalWindowAttn(dim, window_size=window_size, num_heads=num_heads, shift_size=shift_size)
        self.fuse = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, msi_feat: torch.Tensor, hsi_feat: torch.Tensor) -> torch.Tensor:
        local_out = self.local_cnn(torch.cat([msi_feat, hsi_feat], dim=1))
        global_out = self.cross_attn(q_src=msi_feat, kv_src=hsi_feat)
        return hsi_feat + self.fuse(torch.cat([local_out, global_out], dim=1))


def test_query_direction_edge_sharpness() -> dict[str, float]:
    """用一维阶跃边缘（左区域 A、右区域 B）检验 Query 方向对交叉注意力边缘保持的影响。

    HR-MSI 具有清晰阶跃边缘，LR-HSI 经过空间模糊（边缘过渡区混合）；
    无参数余弦注意力权重下，对比：
    - MSI 作 Query 检索 HSI (Q=MSI, K=MSI_align/HSI_shared, V=HSI_spec)
    - 反向 HSI 作 Query 检索 MSI (Q=HSI, K=MSI, V=HSI_spec)
    """
    n = 8
    # 清晰 HR-MSI 边缘结构：左 4 像素为 [1, 0]，右 4 像素为 [0, 1]
    msi = torch.tensor([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 4)  # [8, 2]
    # 模糊 LR-HSI：边界像素 3, 4 被混合为 [0.6, 0.4] 和 [0.4, 0.6]
    hsi_blur = torch.tensor(
        [[1.0, 0.0]] * 3 + [[0.6, 0.4], [0.4, 0.6]] + [[0.0, 1.0]] * 3
    )
    # 真实高光谱值（左区光谱值 10.0，右区光谱值 2.0）
    v_spec = torch.tensor([[10.0]] * 3 + [[6.8], [5.2]] + [[2.0]] * 3)
    tau = 4.0

    # 方向 A：HR-MSI 作 Query（清晰结构主导聚类权重）
    w_msi_q = (tau * (F.normalize(msi, dim=-1) @ F.normalize(hsi_blur, dim=-1).T)).softmax(dim=-1)
    out_msi_q = w_msi_q @ v_spec

    # 方向 B：LR-HSI 作 Query（模糊特征主导权重，边界像素 3,4 向两侧泄漏）
    w_hsi_q = (tau * (F.normalize(hsi_blur, dim=-1) @ F.normalize(msi, dim=-1).T)).softmax(dim=-1)
    out_hsi_q = w_hsi_q @ v_spec

    # 衡量跨边界跳变锐度 |pixel[3] - pixel[4]|（真值跳变越大边缘越清晰，真值为 8.0）
    jump_msi_q = abs(float(out_msi_q[3].item() - out_msi_q[4].item()))
    jump_hsi_q = abs(float(out_hsi_q[3].item() - out_hsi_q[4].item()))
    # 衡量与理想清晰阶跃 [10,10,10,10,2,2,2,2] 的 MAE
    gt_edge = torch.tensor([[10.0]] * 4 + [[2.0]] * 4)
    mae_msi_q = float((out_msi_q - gt_edge).abs().mean().item())
    mae_hsi_q = float((out_hsi_q - gt_edge).abs().mean().item())
    return {
        "jump_msi_q": jump_msi_q,
        "jump_hsi_q": jump_hsi_q,
        "mae_msi_q": mae_msi_q,
        "mae_hsi_q": mae_hsi_q,
    }


def main() -> None:
    torch.manual_seed(42)
    print(f"PyTorch: {torch.__version__} | Device: cpu")

    # 1. 验证 Query 方向对边缘锐度的影响
    edge_res = test_query_direction_edge_sharpness()
    print("\n=== 1. Query 方向边缘保持对比（清晰阶跃真值跳变 = 8.0） ===")
    print(f"HR-MSI 作 Query (推荐): 边界跳变={edge_res['jump_msi_q']:.3f} | 相对清晰真值 MAE={edge_res['mae_msi_q']:.3f}")
    print(f"LR-HSI 作 Query (反向): 边界跳变={edge_res['jump_hsi_q']:.3f} | 相对清晰真值 MAE={edge_res['mae_hsi_q']:.3f}")

    # 2. 验证 Shifted Window 跨边界信息流通（单像素脉冲响应跨越窗口边界测试）
    h, w, c, m = 16, 16, 16, 8
    q_zero = torch.zeros(1, c, h, w)
    kv_impulse = torch.zeros(1, c, h, w)
    kv_impulse[:, :, 7, 7] = 10.0  # 位于左上窗口 (0:8, 0:8) 右下角边界像素 (7,7)

    no_shift = CrossModalWindowAttn(c, window_size=m, num_heads=4, shift_size=0).eval()
    with_shift = CrossModalWindowAttn(c, window_size=m, num_heads=4, shift_size=m // 2).eval()
    with torch.no_grad():
        y_noshift = no_shift(q_zero, kv_impulse)
        y_shift = with_shift(q_zero, kv_impulse)
        # 检查右下相邻窗口像素 (8, 8) 是否接收到来自 (7, 7) 的响应
        cross_noshift = float(y_noshift[0, :, 8, 8].abs().mean().item())
        cross_shift = float(y_shift[0, :, 8, 8].abs().mean().item())
    print("\n=== 2. 窗口边界跨窗信息流通测试（脉冲在 (7,7)，观测相邻窗口 (8,8)） ===")
    print(f"No-Shift (shift=0)   -> 像素 (8,8) 响应幅度 = {cross_noshift:.6f}（完全隔离）")
    print(f"Shifted  (shift=M/2) -> 像素 (8,8) 响应幅度 = {cross_shift:.6f}（成功跨窗交互）")

    # 3. 不同窗口大小 M vs 全局交叉注意力复杂度与耗时对比 (64x64, C=64, heads=4)
    H, W, C, heads = 64, 64, 64, 4
    N = H * W
    x_msi = torch.randn(1, C, H, W)
    x_hsi = torch.randn(1, C, H, W)

    print(f"\n=== 3. 窗口大小 M vs 全局交叉注意力基准 (H=W={H}, C={C}, heads={heads}) ===")
    header = f"{'Mode':<22} | {'Attn元素量':>12} | {'MACs (M)':>10} | {'CPU ms':>8}"
    print(header)
    print("-" * len(header))

    for mode_name, win_m, sh in [
        ("Window M=4  (NoShift)", 4, 0),
        ("Window M=8  (NoShift)", 8, 0),
        ("Window M=8  (Shifted)", 8, 4),
        ("Window M=16 (NoShift)", 16, 0),
        ("Global M=64 (Full)", 64, 0),
    ]:
        mod = CrossModalWindowAttn(C, window_size=win_m, num_heads=heads, shift_size=sh).eval()
        attn_elems = heads * (N // (win_m * win_m)) * (win_m**4)  # = heads * N * M^2
        macs_m = (2 * N * (win_m**2) * C) / 1e6
        reps = 2 if win_m >= 64 else 5
        with torch.no_grad():
            _ = mod(x_msi, x_hsi)
            t0 = time.perf_counter()
            for _ in range(reps):
                out = mod(x_msi, x_hsi)
            ms = (time.perf_counter() - t0) * 1000.0 / reps
            assert out.shape == x_msi.shape
        print(f"{mode_name:<22} | {attn_elems:>12,d} | {macs_m:>10.2f} | {ms:>8.2f}")

    # 4. Hybrid CNN-Transformer 双分支端到端梯度校验
    hybrid = HybridCNNTransformerBlock(dim=32, window_size=8, num_heads=4, shift_size=4)
    xm = torch.randn(1, 32, 32, 32, requires_grad=True)
    xh = torch.randn(1, 32, 32, 32, requires_grad=True)
    yh = hybrid(xm, xh)
    yh.sum().backward()
    assert xm.grad is not None and xh.grad is not None
    print(f"\nHybrid CNN-Transformer Grad check PASS: out={tuple(yh.shape)}, params={sum(p.numel() for p in hybrid.parameters()):,d}")


if __name__ == "__main__":
    main()
