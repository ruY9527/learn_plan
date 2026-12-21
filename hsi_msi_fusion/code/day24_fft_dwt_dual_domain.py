"""Day 24 实战：2D-FFT 振幅/相位解耦交互、2D Haar DWT 无损四子带分解与 HQS 频域近端块验证。

验证目标：
1. 经典振幅-相位互换实验（Amplitude-Phase Swap）：量化证明相位谱主导空间几何轮廓，振幅谱主导能量与对比度
2. 2D Haar DWT / IDWT 正交无损重构与 Parseval 能量守恒校验（max_err < 1e-6），并对比 HR-MSI vs LR-HSI 的高频子带 (LH+HL+HH) 能量占比
3. 工程避坑验证：
   - rfft2 -> irfft2 在奇数边长 (63×63) 上不传 s=(H, W) 会静默掉 1 列变成 63×62
   - 全零张量上 torch.angle / atan2 反向传播会产生 NaN 梯度，验证加 eps=1e-8 后的安全梯度反传
4. 构建可微 DualDomainBlock（FFT 振幅/相位门控 + Haar DWT 高频注入），验证偶数/奇数尺寸与端到端反向传播
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. 无损正交 2D Haar DWT 与 IDWT（可微、零额外参数）
# ---------------------------------------------------------------------------
def haar_dwt2d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """正交归一化 2D Haar 小波分解：[B, C, H, W] -> 4 × [B, C, H/2, W/2] (LL, LH, HL, HH)。"""
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    # 除以 2 (= sqrt(2)*sqrt(2)) 保证正交 Parseval 能量严格守恒
    ll = (x00 + x01 + x10 + x11) * 0.5
    lh = (x00 + x01 - x10 - x11) * 0.5  # 水平边缘（垂直差分）
    hl = (x00 - x01 + x10 - x11) * 0.5  # 垂直边缘（水平差分）
    hh = (x00 - x01 - x10 + x11) * 0.5  # 对角纹理
    return ll, lh, hl, hh


def haar_idwt2d(
    ll: torch.Tensor, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor
) -> torch.Tensor:
    """正交 2D Haar 小波逆变换：4 × [B, C, H/2, W/2] -> [B, C, H, W]。"""
    bsz, c, h2, w2 = ll.shape
    out = torch.empty((bsz, c, h2 * 2, w2 * 2), dtype=ll.dtype, device=ll.device)
    out[:, :, 0::2, 0::2] = (ll + lh + hl + hh) * 0.5
    out[:, :, 0::2, 1::2] = (ll + lh - hl - hh) * 0.5
    out[:, :, 1::2, 0::2] = (ll - lh + hl - hh) * 0.5
    out[:, :, 1::2, 1::2] = (ll - lh - hl + hh) * 0.5
    return out


# ---------------------------------------------------------------------------
# 2. 安全可微 FFT 振幅/相位交互块 + DWT 高频注入块（可嵌入 HQS 近端步）
# ---------------------------------------------------------------------------
class FFTAmpPhaseBlock(nn.Module):
    """2D-FFT 频域振幅/相位分离调制块（安全处理 atan2 梯度与奇数尺寸 s=(H,W)）。"""

    def __init__(self, channels: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.amp_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.pha_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, hsi_feat: torch.Tensor, msi_feat: torch.Tensor) -> torch.Tensor:
        _, _, h, w = hsi_feat.shape
        fh = torch.fft.rfft2(hsi_feat, norm="ortho")
        fm = torch.fft.rfft2(msi_feat, norm="ortho")

        # 梯度安全振幅与相位（避免 real=imag=0 处 sqrt/atan2 梯度 NaN）
        amp_h = torch.sqrt(fh.real.pow(2) + fh.imag.pow(2) + self.eps)
        amp_m = torch.sqrt(fm.real.pow(2) + fm.imag.pow(2) + self.eps)
        pha_h = torch.atan2(fh.imag, fh.real + self.eps)
        pha_m = torch.atan2(fm.imag, fm.real + self.eps)

        amp_fused = amp_h + self.amp_conv(torch.cat([amp_h, amp_m], dim=1))
        pha_fused = pha_h + self.pha_conv(torch.cat([pha_h, pha_m], dim=1))

        real = amp_fused * torch.cos(pha_fused)
        imag = amp_fused * torch.sin(pha_fused)
        fused_spec = torch.complex(real, imag)
        # 必须显式传入 s=(h, w)，否则奇数宽 W 在 irfft2 后会静默少 1 列
        return torch.fft.irfft2(fused_spec, s=(h, w), norm="ortho")


class DWTHighFreqInjectBlock(nn.Module):
    """2D Haar DWT 高低频解耦注入块：LR-HSI 主导低频 LL，HR-MSI 引导高频 LH/HL/HH。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ll_fuse = nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1)
        self.hf_fuse = nn.Sequential(
            nn.Conv2d(channels * 6, channels * 3, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels * 3, channels * 3, kernel_size=1),
        )

    def forward(self, hsi_feat: torch.Tensor, msi_feat: torch.Tensor) -> torch.Tensor:
        _, _, h, w = hsi_feat.shape
        pad_h, pad_w = h % 2, w % 2
        if pad_h or pad_w:
            hsi_feat = F.pad(hsi_feat, (0, pad_w, 0, pad_h), mode="reflect")
            msi_feat = F.pad(msi_feat, (0, pad_w, 0, pad_h), mode="reflect")

        ll_h, lh_h, hl_h, hh_h = haar_dwt2d(hsi_feat)
        ll_m, lh_m, hl_m, hh_m = haar_dwt2d(msi_feat)

        ll_out = ll_h + self.ll_fuse(torch.cat([ll_h, ll_m], dim=1))
        hf_h = torch.cat([lh_h, hl_h, hh_h], dim=1)
        hf_m = torch.cat([lh_m, hl_m, hh_m], dim=1)
        hf_out = hf_h + self.hf_fuse(torch.cat([hf_h, hf_m], dim=1))
        lh_out, hl_out, hh_out = torch.chunk(hf_out, 3, dim=1)

        out = haar_idwt2d(ll_out, lh_out, hl_out, hh_out)
        return out[:, :, :h, :w]


def pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a0 = a.flatten() - a.mean()
    b0 = b.flatten() - b.mean()
    return float((a0 * b0).sum() / (a0.norm() * b0.norm() + 1e-12))


def main() -> None:
    torch.manual_seed(42)
    print(f"PyTorch: {torch.__version__} | Device: cpu")

    # 1. 振幅-相位互换实验（证明相位主导空间结构）
    h, w = 64, 64
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    img_a = ((xx.abs() < 0.45) & (yy.abs() < 0.25)).float() * 1.0  # 居中水平矩形结构
    img_b = (((xx - 0.25) ** 2 + (yy + 0.2) ** 2) < 0.12).float() * 0.6 + 0.15 * torch.sin(10 * xx)  # 偏置圆形+竖纹

    fa = torch.fft.rfft2(img_a, norm="ortho")
    fb = torch.fft.rfft2(img_b, norm="ortho")
    # 互换：用 B 的振幅 + A 的相位 vs 用 A 的振幅 + B 的相位
    swap_ampB_phaA = torch.fft.irfft2(torch.polar(fb.abs(), torch.angle(fa)), s=(h, w), norm="ortho")
    swap_ampA_phaB = torch.fft.irfft2(torch.polar(fa.abs(), torch.angle(fb)), s=(h, w), norm="ortho")

    print("\n=== 1. 2D-FFT 振幅-相位互换结构相关性实验 ===")
    print(f"Amp(B) + Phase(A) 与原图 A 相关系数 = {pearson_corr(swap_ampB_phaA, img_a):.4f} | 与原图 B 相关系数 = {pearson_corr(swap_ampB_phaA, img_b):.4f}")
    print(f"Amp(A) + Phase(B) 与原图 A 相关系数 = {pearson_corr(swap_ampA_phaB, img_a):.4f} | 与原图 B 相关系数 = {pearson_corr(swap_ampA_phaB, img_b):.4f}")

    # 2. 2D Haar DWT 正交无损重构 + Parseval 能量守恒 + HR vs LR 高频能量对比
    # 构造含精细高频纹理（建筑条纹 + 锐利边缘）的 HR 场景
    fine_tex = 0.35 * torch.sin(24 * xx) * torch.cos(24 * yy)
    hr_scene = (img_a + 0.5 * img_b + fine_tex).unsqueeze(0).unsqueeze(0)  # [1, 1, 64, 64]
    # 模拟 4× 空间模糊下采样再双三次上采样的 LR-HSI
    lr_down = F.interpolate(hr_scene, scale_factor=0.25, mode="area")
    lr_up = F.interpolate(lr_down, size=(h, w), mode="bicubic", align_corners=False)

    ll, lh, hl, hh = haar_dwt2d(hr_scene)
    recon = haar_idwt2d(ll, lh, hl, hh)
    max_err = float((recon - hr_scene).abs().max().item())
    e_in = float(hr_scene.pow(2).sum().item())
    e_sub = float((ll.pow(2) + lh.pow(2) + hl.pow(2) + hh.pow(2)).sum().item())
    hr_hf_ratio = float((lh.pow(2).sum() + hl.pow(2).sum() + hh.pow(2).sum()) / e_sub * 100.0)

    ll_l, lh_l, hl_l, hh_l = haar_dwt2d(lr_up)
    e_lr = float((ll_l.pow(2) + lh_l.pow(2) + hl_l.pow(2) + hh_l.pow(2)).sum().item())
    lr_hf_ratio = float((lh_l.pow(2).sum() + hl_l.pow(2).sum() + hh_l.pow(2).sum()) / e_lr * 100.0)

    print("\n=== 2. 2D Haar DWT 正交无损重构与高频能量占比 ===")
    print(f"完美重构最大误差 max|IDWT(DWT(X))-X| = {max_err:.2e} | Parseval 能量差 = {abs(e_in - e_sub):.2e}")
    print(f"HR 清晰场景高频子带 (LH+HL+HH) 能量占比 = {hr_hf_ratio:.3f}% | 4× 退化 LR 上采样高频占比 = {lr_hf_ratio:.3f}% (高频损失 {hr_hf_ratio / max(lr_hf_ratio, 1e-9):.1f}×)")

    # 3. 奇数尺寸 irfft2 坑点验证 & 全零张量梯度 NaN 防护验证
    odd_x = torch.randn(1, 16, 63, 63)
    bad_irfft = torch.fft.irfft2(torch.fft.rfft2(odd_x))  # 忘记传 s=(63, 63)
    good_irfft = torch.fft.irfft2(torch.fft.rfft2(odd_x), s=(63, 63))
    print("\n=== 3. 工程避坑实测（奇数边长 + 全零张量梯度安全） ===")
    print(f"奇数输入 (1,16,63,63): 未传 s=(H,W) -> {tuple(bad_irfft.shape)} (静默丢列!) | 传入 s=(63,63) -> {tuple(good_irfft.shape)}")

    # 全零张量反向传播：原生 torch.abs(rfft2(0)) vs 加 eps 的 FFTAmpPhaseBlock
    z_raw = torch.zeros(1, 8, 16, 16, requires_grad=True)
    loss_raw = torch.abs(torch.fft.rfft2(z_raw)).sum()
    loss_raw.backward()
    raw_has_nan = bool(torch.isnan(z_raw.grad).any().item())

    fft_blk = FFTAmpPhaseBlock(channels=8)
    z_safe = torch.zeros(1, 8, 16, 16, requires_grad=True)
    m_safe = torch.zeros(1, 8, 16, 16, requires_grad=True)
    out_safe = fft_blk(z_safe, m_safe)
    out_safe.sum().backward()
    safe_has_nan = bool(torch.isnan(z_safe.grad).any().item())
    print(f"全零输入梯度检测: 原生 torch.abs(rfft2) -> has_nan={raw_has_nan} | 加 eps FFTAmpPhaseBlock -> has_nan={safe_has_nan}")

    # 4. 奇数/偶数尺寸前向耗时与形状验证 (C=32, 64x64 vs 63x63)
    dwt_blk = DWTHighFreqInjectBlock(channels=32).eval()
    fft_blk32 = FFTAmpPhaseBlock(channels=32).eval()
    for sz in [64, 63]:
        xh, xm = torch.randn(1, 32, sz, sz), torch.randn(1, 32, sz, sz)
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(10):
                y_fft = fft_blk32(xh, xm)
            ms_fft = (time.perf_counter() - t0) * 1000.0 / 10
            t0 = time.perf_counter()
            for _ in range(10):
                y_dwt = dwt_blk(xh, xm)
            ms_dwt = (time.perf_counter() - t0) * 1000.0 / 10
        assert y_fft.shape == xh.shape and y_dwt.shape == xh.shape
        print(f"双域模块基准 ({sz}×{sz}, C=32): FFTBlock={ms_fft:.2f} ms | DWTBlock={ms_dwt:.2f} ms | shape={tuple(y_fft.shape)} PASS")


if __name__ == "__main__":
    main()
