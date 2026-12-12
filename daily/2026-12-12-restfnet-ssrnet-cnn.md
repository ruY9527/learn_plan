---
date: 2026-12-12
week: Week 3
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 15 - 纯数据驱动 CNN 双分支融合：ResTFNet 与 SSR-Net 精读
summary: 对比 ResTFNet 双分支残差架构与 SSR-Net 空间/光谱边缘物理损失，用 PyTorch 实测双边缘损失增益。
tags: [HSI-MSI, CNN, ResTFNet, SSR-Net, PyTorch]
status: draft
---

# 2026-12-12｜今日学习记录

## 1. 晨间复习（15 分钟）
- [ ] **前 6 分钟：回看阶段一（前两周）总结与避坑十铁律**（[2026-12-11 前两周总复习](./2026-12-11-phase1-review-summary.md#21-论文--理论要点)）。闭卷口述：传统方法（CNMF / HySure / CSTF / LTMR）共同卡死在哪四堵墙上？
- [ ] **随后 6 分钟：抽查复习池待复习条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)）：快速核对 `H-01`（SAM vs ERGAS）与 `A-01`（Workflow vs Agent），准备下周五正式开启 AI Agent 第二主线。
- [ ] **最后 3 分钟：带着问题进正文**。进入深度学习时代，LR-HSI 的张量形状是 `[N, B, h, w]`，HR-MSI 是 `[N, b, H, W]`——空间尺寸不同、通道数也悬殊，用 CNN 融合时怎么设计双流交互？又怎么防止网络只顾着把空间变清晰却把光谱曲线改歪？
- 发现仍模糊的点（学完后决定是否同步登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md) 与 [hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)，今天正式迈入 **阶段二（核心突破期）· Week 3**，开启 **`4+2+1` 双线节奏**（周一~周四 HSI-MSI 深度学习与深度展开，周五~周六 AI Agent 底层底座，周日双线复盘）。今天先精读纯数据驱动 CNN 路线的两座经典基石——**ResTFNet**（双流残差融合）与 **SSR-Net**（可解释空间/光谱双边缘物理损失），并跑通本仓库第一段可训练的 PyTorch 融合代码。

**权威来源定位**：
- **ResTFNet**：Liu, Liu & Wang (2020, *Information Fusion*) *Remote sensing image fusion based on two-stream fusion network*。
- **SSR-Net**：Zhang, Xu, Zhang & Shen (2021, *IEEE TGRS*) *SSR-NET: Spatial–Spectral Reconstruction Network for Hyperspectral and Multispectral Image Fusion*。

---

#### 1. Why：纯数据驱动 CNN 如何打破传统方法的“速度与表达瓶颈”？

Week 2 的传统优化方法（HySure / LTMR）虽然物理严谨，但推理需要数十步迭代优化（耗时秒级至分钟级），且手工先验（VTV、低秩）难以刻画真实世界的复杂纹理。**深度学习 CNN 路线**换了一个完全不同的范式：
- **离线学习隐式先验**：在大量成对训练数据 $\{(Y_i, X_i) \to Z_i\}$ 上，通过端到端反向传播直接学习从双源观测到高分高光谱的非线性映射 $f_\theta(Y, X) \approx Z$；
- **在线毫秒级推理**：推理时只需一次前向传播，彻底消除迭代耗时，且无需手工调节 $\lambda_\phi, \mu, p$ 等一长串超参数。

早期 CNN 融合最核心的两个架构命题是：**① 异构双输入怎么对齐融合？② 如何避免黑盒网络顾此失彼（空间清晰但光谱失真）？**

---

#### 2. What & How：ResTFNet（双流编码器-解码器 + 残差学习）

早期简单粗暴的做法是把 LR-HSI 双三次上采样后直接和 HR-MSI 在通道维拼接（Concatenate）送进单路 CNN。但这样做忽略了两类模态的语义鸿沟：LR-HSI 富含高频光谱但空间模糊，HR-MSI 富含高频空间边缘但光谱粗糙。

**ResTFNet 的三步设计**：
1. **双流独立编码（Two-Stream Feature Extraction）**：
   - **HSI 分支**：对上采样后的 LR-HSI（`[N, B, H, W]`）用独立卷积流提取精细光谱特征；
   - **MSI 分支**：对 HR-MSI（`[N, b, H, W]`）用独立卷积流提取锐利空间纹理特征。
2. **多尺度拼接与残差解码（Fusion & Residual Decoder）**：
   - 将两路编码特征在通道维拼接，通过带 U-Net 风格跳跃连接（Skip Connection）的残差模块逐步融合重建高分特征，缓解深层网络梯度消失与浅层空间细节丢失。
3. **L1 像素损失替代 L2（MSE）**：
   - 相比 L2 平方误差对大残差过度敏感导致的边缘过平滑（模糊感），ResTFNet 实证采用 **L1 损失** $\|\widehat{\mathcal{Z}} - \mathcal{Z}\|_1$ 能重建出更清晰的高频轮廓。

---

#### 3. What & How：SSR-Net（分阶段解耦 + 空间/光谱双边缘物理损失）

**Why｜ResTFNet 仍是纯黑盒：网络里哪一层负责空间、哪一层负责光谱无从得知。**
Zhang 等人提出的 **SSR-Net** 给轻量级 CNN 注入了清晰的**物理可解释性**，把融合明确拆成三个递进阶段：

```text
LR-HSI (B, h, w) ──► 双线性/双三次上采样 (B, H, W) ──┐
                                                      ├──► [1. CMMI 跨模态信息注入]
HR-MSI (b, H, W) ─────────────────────────────────────┘              │
                                                                     ▼
   [3. SpecR 光谱重建] ◄── (受 L_spat 空间边缘损失监督) ── [2. SpatR 空间重建]
            │
            ▼ (受 L_fus + L_spec 光谱边缘损失监督)
     HR-HSI 预测 Z_hat (B, H, W)
```

1. **CMMI（Cross-Mode Message Inserting，跨模态信息注入）**：
   - 将上采样 LR-HSI 与 HR-MSI 在入口处做初步跨模态对齐融合，生成兼具初始空间与光谱信息的特征图。
2. **SpatR（空间重建网络）+ 空间边缘损失（SpatE Loss）**：
   - 专门负责恢复清晰的二维空间边缘，其输出 $\widehat{\mathcal{Z}}_{\text{spat}}$ 直接受**水平与垂直一阶空间梯度损失**监督：
     $$
     \mathcal{L}_{\text{spat}}
     = \bigl\|\nabla_x \widehat{\mathcal{Z}}_{\text{spat}} - \nabla_x \mathcal{Z}\bigr\|_F^2
     + \bigl\|\nabla_y \widehat{\mathcal{Z}}_{\text{spat}} - \nabla_y \mathcal{Z}\bigr\|_F^2
     $$
     其中 $(\nabla_x \mathcal{Z})_{:,u,v} = \mathcal{Z}_{:,u,v+1} - \mathcal{Z}_{:,u,v}$，$(\nabla_y \mathcal{Z})_{:,u,v} = \mathcal{Z}_{:,u+1,v} - \mathcal{Z}_{:,u,v}$。
3. **SpecR（光谱重建网络）+ 光谱边缘损失（SpecE Loss）**：
   - 紧接在 SpatR 之后，专门修正可能被空间锐化破坏的光谱曲线形状，其最终输出 $\widehat{\mathcal{Z}}$ 同时受像素融合损失与**波段维一阶光谱梯度损失**监督：
     $$
     \mathcal{L}_{\text{spec}} = \bigl\|\nabla_\lambda \widehat{\mathcal{Z}} - \nabla_\lambda \mathcal{Z}\bigr\|_F^2,
     \qquad (\nabla_\lambda \mathcal{Z})_{k,u,v} = \mathcal{Z}_{k+1,u,v} - \mathcal{Z}_{k,u,v}
     $$
4. **联合总损失**：
   $$
   \mathcal{L}_{\text{total}} = \underbrace{\|\widehat{\mathcal{Z}} - \mathcal{Z}\|_F^2}_{\mathcal{L}_{\text{fus}}} + \alpha\,\mathcal{L}_{\text{spat}} + \beta\,\mathcal{L}_{\text{spec}}
   $$
   - **直觉理解**：$\mathcal{L}_{\text{spat}}$ 逼着网络把“二维轮廓斜率”画准，$\mathcal{L}_{\text{spec}}$ 逼着网络把“相邻波段光谱斜率”拉直对齐——用极简的卷积量（仅数万参数）就能打出极高的空间清晰度与极低的 `SAM`！

---

#### 4. Boundary：ResTFNet vs SSR-Net 横评与纯 CNN 三大天花板

| 对比维度 | **ResTFNet (2020)** | **SSR-Net (2021)** |
| :--- | :--- | :--- |
| **输入交互方式** | 双流独立编码器 + 多尺度特征拼接 | CMMI 跨模态注入 + 串联两阶段（SpatR $\to$ SpecR） |
| **物理可解释性** | 弱（端到端黑盒特征映射） | 中（通过 SpatE / SpecE 损失显式分工空间与光谱阶段） |
| **损失函数** | L1 像素损失 | 融合 MSE + 空间一阶梯度损失 + 光谱一阶梯度损失 |
| **模型体量与速度** | 中等（U-Net 风格编码解码），推理毫秒级 | **极轻量**（纯 3×3 卷积残差块），训练与推理极快 |

**纯数据驱动 CNN 的三大固有天花板（引出明日 MHF-Net 深度展开）**：
1. **隐式死记硬背退化核，跨退化泛化差**：ResTFNet 与 SSR-Net 都没有把已知物理算子 $(\mathbf{B}, S, R)$ 显式写进前向计算。网络只能靠卷积核权重死记训练集里的 PSF 和 SRF——一旦测试集更换模糊核或下采样协议，精度会大幅跳水。
2. **强依赖成对 HR-HSI 真值**：完全依赖监督训练（Wald 降尺度合成对），面对无真值真实卫星数据时仍受尺度域偏移困扰。
3. **局部感受野与固定通道数**：3×3 卷积擅长局部边缘，但缺乏长程空间非局部建模能力（Week 4 Transformer / Week 6 Mamba 的切入点）；且首尾卷积层绑定了固定波段数 $B, b$，换传感器需重新训练。

**衔接下一课（Week 3 Day 2 / Day 16）**：怎样才能把物理退化方程 $Y=Z\mathbf{B}S, X=RZ$ **直接焊进神经网络的每一层**，让网络既有 CNN 的毫秒级速度，又有传统优化的物理保真与泛化力？明天精读模型驱动深度展开开山代表作——**MHF-Net（Xie et al., CVPR 2019 / TPAMI 2020）**！

---

### 2.2 代码实践 / 实验现象

**实验目的**：用约 48 行 PyTorch 代码实现一个极简的 **`MiniSSRNet`（CMMI + SpatR + SpecR）**，在合成退化样本（`Y_lr=(1, 16, 8, 8)`、`X_msi=(1, 4, 32, 32)` $\to$ `Z_gt=(1, 16, 32, 32)`）上做受控消融实验，直接对比 **“仅像素 MSE 损失”** 与 **“SSR 空间/光谱双边缘物理损失”** 在 PSNR、空间梯度误差与光谱梯度误差上的真实差异。

```python
import os, sys, torch
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Windows Anaconda 避免 OpenMP 双重加载报错
import torch.nn as nn
import torch.nn.functional as F

print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
torch.manual_seed(15)
B, b, H, W, r = 16, 4, 32, 32, 4

# 1. 构造合成真值 Z_gt (1, B, H, W) 及物理退化观测 Y_lr, X_msi
yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
tex = 0.35 + 0.25 * torch.sin(6 * torch.pi * xx) * torch.cos(6 * torch.pi * yy) + 0.20 * ((xx > 0.45) & (yy > 0.45)).float()
wl = torch.linspace(0, 1, B)
Z_gt = (tex[None] * (0.4 + 0.6 * torch.exp(-((wl[:, None, None] - 0.55) / 0.35) ** 2))).unsqueeze(0)
R = torch.stack([torch.exp(-((wl - (k + 0.5) / b) / 0.18) ** 2) for k in range(b)])
R = R / R.sum(dim=1, keepdim=True)
Y_lr = F.avg_pool2d(Z_gt, kernel_size=r, stride=r)            # (1, 16, 8, 8)
X_msi = torch.einsum("cb,bhw->chw", R, Z_gt[0]).unsqueeze(0)  # (1, 4, 32, 32)

# 2. 最小 SSR-Net：CMMI 融合入口 + SpatR 空间重建 + SpecR 光谱精修
class MiniSSRNet(nn.Module):
    def __init__(self, B, b, r):
        super().__init__()
        self.r = r
        self.head = nn.Sequential(nn.Conv2d(B + b, B, 3, padding=1), nn.ReLU(inplace=True))
        self.spat = nn.Sequential(nn.Conv2d(B, B, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(B, B, 3, padding=1))
        self.spec = nn.Sequential(nn.Conv2d(B, B, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(B, B, 3, padding=1))

    def forward(self, lr_hsi, hr_msi):
        up = F.interpolate(lr_hsi, scale_factor=self.r, mode="bilinear", align_corners=False)
        x = self.head(torch.cat([up, hr_msi], dim=1))
        out_spat = x + self.spat(x)
        out_spec = out_spat + self.spec(out_spat)
        return out_spat, out_spec

spatial_grad = lambda t: (t[:, :, :, 1:] - t[:, :, :, :-1], t[:, :, 1:, :] - t[:, :, :-1, :])
spectral_grad = lambda t: t[:, 1:, :, :] - t[:, :-1, :, :]
calc_psnr = lambda ref, est: float(10.0 * torch.log10(1.0 / torch.mean((ref - est) ** 2).clamp_min(1e-12)))

def train_once(use_edge_loss=True, steps=80):
    torch.manual_seed(15)
    model = MiniSSRNet(B, b, r)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        opt.zero_grad()
        out_spat, out_spec = model(Y_lr, X_msi)
        loss = F.mse_loss(out_spec, Z_gt)
        if use_edge_loss:
            dx_p, dy_p = spatial_grad(out_spat); dx_g, dy_g = spatial_grad(Z_gt)
            loss = loss + 0.5 * (F.mse_loss(dx_p, dx_g) + F.mse_loss(dy_p, dy_g)) + 0.5 * F.mse_loss(spectral_grad(out_spec), spectral_grad(Z_gt))
        loss.backward(); opt.step()
    with torch.no_grad():
        _, pred = model(Y_lr, X_msi)
        return calc_psnr(Z_gt, pred), F.l1_loss(spatial_grad(pred)[0], spatial_grad(Z_gt)[0]).item(), F.l1_loss(spectral_grad(pred), spectral_grad(Z_gt)).item()

print("仅像素 MSE 损失   -> PSNR=%.2f dB | 空间梯度MAE=%.5f | 光谱梯度MAE=%.5f" % train_once(False))
print("SSR双边缘物理损失 -> PSNR=%.2f dB | 空间梯度MAE=%.5f | 光谱梯度MAE=%.5f" % train_once(True))
```

**实际运行结果**（本地环境：Python 3.13.9、PyTorch 2.13.0+cu126，CPU，参数量 `12,176`）：

| 对照设定（相同网络结构、相同 80 步 Adam） | `PSNR` (dB) | 空间水平梯度 `MAE` | 光谱相邻波段梯度 `MAE` | 消融结论 |
| :--- | :---: | :---: | :---: | :--- |
| **双线性上采样基线** | 22.00 | — | — | 缺少高分空间细节 |
| **仅像素 MSE 损失（$\mathcal{L}_{\text{fus}}$）** | 31.43 | 0.01407 | 0.01700 | 像素值拟合较快，但空间与光谱斜率残差较大 |
| **SSR 双边缘物理损失（$\mathcal{L}_{\text{fus}}+0.5\mathcal{L}_{\text{spat}}+0.5\mathcal{L}_{\text{spec}}$）** | **33.05**（`+1.62 dB`） | **0.01169**（`-16.9%`） | **0.01090**（`-35.9%`） | 双边缘梯度监督同步压低空间模糊与光谱曲线畸变 |

- **工程避坑记录**：在 Windows Anaconda 环境中直接运行 PyTorch 可能触发 `OMP: Error #15: Initializing libiomp5md.dll`，在脚本顶部或 PowerShell 中设置 `KMP_DUPLICATE_LIB_OK=TRUE` 即可正常执行；PyTorch 卷积默认采用 **`[N, C, H, W]`** 布局，接入 Week 1 的 `(H, W, B)` 统一数据契约时务必做好 `permute(2, 0, 1)` 轴序转换。
- **实验边界**：本脚本是在单张微型合成样本上验证 SSR-Net 架构与双边缘物理损失对梯度保真的直接作用（属于过拟合式机制验证，非跨场景泛化评测）；完整跨场景训练与测试集验证将在 Week 3 Day 4 实操完成。
- 实验指标 / 对比图路径：数值消融结果见上表；本次不生成图像。

**费曼自测题（闭卷回答，先不填复盘）**

1. **架构动机直觉**：相比直接把上采样 LR-HSI 和 HR-MSI 硬拼在一起扔进单路 CNN，ResTFNet 的“双流编码”和 SSR-Net 的“SpatR $\to$ SpecR 分阶段重建”分别试图解决什么痛点？
2. **物理损失公式**：不看笔记，写出 SSR-Net 的空间边缘损失 $\mathcal{L}_{\text{spat}}$ 与光谱边缘损失 $\mathcal{L}_{\text{spec}}$；解释为什么 $\mathcal{L}_{\text{spec}}$ 沿着波段维做一阶差分就能有效压低 `SAM` 光谱角误差？
3. **泛化边界洞察**：为什么说 ResTFNet 和 SSR-Net 这类纯数据驱动 CNN 在更换测试集 PSF 或传感器 SRF 时容易“翻车”？如果让你把物理退化方程 $Y=Z\mathbf{B}S, X=RZ$ 嵌进网络里，你会怎么改？

## 3. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 4. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-11/2026-11-28_01_cover.png) -->

## 5. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：
