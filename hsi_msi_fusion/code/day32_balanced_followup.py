"""Day 32 诊断追测：梯度量级对齐与 SE 门控初始化修复后的控制变量消融.

针对首轮消融（M0~M4）暴露的两大真实问题做单因子修复验证：
1. 问题 1：w_spec=0.25 / w_sam=0.50 未对齐梯度量级，反而拉低 mPSNR（31.88 -> 31.25）；
   修复：下调为量级均衡权重（w_spec=0.05, w_sam=0.05, w_spat=0.05, w_dc=0.05）。
2. 问题 2：朴素 SEBlock 乘法门控在 lr=2.5e-3 下出现 ±2.48 dB 的极端种子方差；
   修复：对 SE 最后一个 1x1 卷积采用零初始化 + 残差式缩放 (1 + tanh/sigmoid-0.5) 或
        `x * (1.0 + 0.5 * (2*sig - 1))` 有界稳健门控，避免早期梯度窒息与饱和崩塌。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from day32_loss_module_ablation import (
    FusionResNet,
    build_hsi_scene,
    charbonnier_loss,
    cosine_sam_loss,
    degrade_spatial,
    degrade_spectral,
    evaluate_metrics,
    lr_factor,
    make_gaussian_psf,
    make_srf,
    save_ablation_figure,
    seed_everything,
    spatial_grad_loss,
    spectral_grad_loss,
)


class StableSEBlock(nn.Module):
    """零初始化有界残差 SE 门控: x * (1 + 0.5 * tanh(fc(gap(x)))), 初始等价恒等映射."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = 1.0 + 0.5 * torch.tanh(self.fc2(self.act(self.fc1(self.gap(x)))))
        return x * gate


def patch_stable_se(model: nn.Module) -> nn.Module:
    for block in model.body:
        block.se = StableSEBlock(block.conv2.out_channels)
    return model


def run_variant(
    name: str,
    use_stable_se: bool,
    w_spec: float,
    w_sam: float,
    w_spat: float,
    w_dc: float,
    seeds: list[int],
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
) -> tuple[dict[str, dict[str, float]], np.ndarray]:
    rows = []
    pred42 = None
    for sd in seeds:
        seed_everything(sd)
        model = FusionResNet(B=train_gt.shape[1], b=train_x.shape[1], hidden=48, n_blocks=4, use_se=False)
        if use_stable_se:
            model = patch_stable_se(model)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)

        for step in range(steps):
            factor = lr_factor(step, steps, warmup_steps=15)
            for pg in opt.param_groups:
                pg["lr"] = 2.5e-3 * factor
            model.train()
            idx = torch.randint(0, train_gt.shape[0], (4,), device=device)
            pred = model(train_yup[idx], train_x[idx])
            gt_b = train_gt[idx]

            loss = charbonnier_loss(pred, gt_b)
            if w_spec > 0:
                loss = loss + w_spec * spectral_grad_loss(pred, gt_b)
            if w_sam > 0:
                loss = loss + w_sam * cosine_sam_loss(pred, gt_b)
            if w_spat > 0:
                loss = loss + w_spat * spatial_grad_loss(pred, gt_b)
            if w_dc > 0:
                y_hat = degrade_spatial(pred, psf, ratio=ratio)
                x_hat = degrade_spectral(pred, R)
                loss = loss + w_dc * (F.l1_loss(y_hat, train_y[idx]) + F.l1_loss(x_hat, train_x[idx]))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            pred_test = model(test_yup, test_x)
        m = evaluate_metrics(pred_test, test_gt, ratio=ratio)
        rows.append(m)
        if sd == 42:
            pred42 = pred_test[0].detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy()

    stats = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))}
             for k in ["mPSNR", "mSSIM", "SAM", "ERGAS"]}
    print(
        f"{name:<22} | "
        f"mPSNR={stats['mPSNR']['mean']:.2f}±{stats['mPSNR']['std']:.2f} | "
        f"mSSIM={stats['mSSIM']['mean']:.4f}±{stats['mSSIM']['std']:.4f} | "
        f"SAM={stats['SAM']['mean']:.4f}±{stats['SAM']['std']:.4f} | "
        f"ERGAS={stats['ERGAS']['mean']:.4f}±{stats['ERGAS']['std']:.4f}"
    )
    return stats, pred42


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 1024, 2026]
    H, W, B, b, ratio = 128, 128, 31, 4, 4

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

    configs = [
        ("F0_Base_Charb", False, 0.0, 0.0, 0.0, 0.0),
        ("F1_Bal_Spec_SAM", False, 0.05, 0.05, 0.0, 0.0),
        ("F2_Bal_StableSE", True, 0.05, 0.05, 0.0, 0.0),
        ("F3_Bal_StableSE_Full", True, 0.05, 0.05, 0.05, 0.05),
    ]
    out = {}
    preds42 = {}
    for name, use_se, ws, wa, wp, wd in configs:
        st, p42 = run_variant(
            name, use_se, ws, wa, wp, wd, seeds,
            train_gt, train_yup, train_y, train_x, test_gt, test_yup, test_x, psf, R, device
        )
        out[name] = st
        preds42[name] = p42

    Path("output/day32_balanced_followup.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved output/day32_balanced_followup.json")


if __name__ == "__main__":
    main()
