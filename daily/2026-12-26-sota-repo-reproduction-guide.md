---
date: 2026-12-26
week: Week 5
track: hsi-msi
secondaryTracks: [research-craft, nn-foundations]
type: study
topic: Day 29 - 跑通第 2 个代表性开源仓库：SOTA 复现工程结构与口径对齐审计
summary: 拆解顶会 HSI-MSI 开源仓库标准结构，量化复现中 4 类隐形口径差（最多差 3.35 dB）并给出权重预检脚本。
tags: [HSI-MSI, 开源复现, PyTorch, 评价口径, 实验工程]
hasCards: false
status: draft
---

# 2026-12-26｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **“跑出低 1~3 dB”90% 不是模型写错，而是口径没对齐**：在今天的本地口径审计实测中，同一张预测图仅因为把 `MAX=1.0` 换成 `MAX=gt.max()=0.68`，`mPSNR` 就凭空暴跌 **`-3.35 dB`**（`33.76 → 30.41 dB`）；把 `mPSNR` 误读成 `gPSNR` 又低了 **`0.53 dB`**；把 `SAM` 弧度当角度直接差 **`57.30×`**。
> 2. **顶会开源仓库必须按“5 层契约”逐层验收**：**配置与随机种子层 → 数据读取与轴序层 → 退化算子与归一化层 → 模型权重与 `state_dict` 对齐层 → 评测脚本口径层**。只有先用“作者预训练权重 + 官方测试脚本”对齐到小数点后两位，才能开始改模型或做消融。
> 3. **严禁无脑使用 `load_state_dict(..., strict=False)`**：当仓库升级变量名（如 `temp → scale`）或切换数据集波段数（`128 → 31`）时，`strict=False` 会静默跳过漏载层并使用随机初始化权重跑完测试，必须强制打印匹配覆盖率与 `missing / unexpected / shape_mismatch` 三张表。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 5 五大基准数据集](./2026-12-02-hsi-benchmark-datasets.md)；[Day 18 多场景训练评测流水线](./2026-12-15-multi-scene-pipeline-benchmark.md)；[Day 28 Week 4 双线复盘](./2026-12-25-week4-dual-track-review.md) | 顶会开源仓库 5 层标准结构、MATLAB/HDF5 与 PyTorch 轴序/缩放陷阱、`state_dict` 严格预检、论文口径对齐 | Day 30 融合损失函数全解；Day 31–32 可复现消融实验与模块改进 | [PyTorch Reproducibility](https://pytorch.org/docs/stable/notes/reproducibility.html)；[MHF-Net](https://github.com/XieQi2015/MHF-net)；[Fusformer](https://github.com/JFHu/Fusformer)；[MST++](https://github.com/caiyuanhao1998/MST-plus-plus) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [PyTorch 官方可复现性指南（Reproducibility）](https://pytorch.org/docs/stable/notes/reproducibility.html) | PyTorch Docs | 查清 `use_deterministic_algorithms`、cuDNN 标志与 `DataLoader` 多进程种子 |
| 必读 | [MHF-Net 官方源码仓库](https://github.com/XieQi2015/MHF-net) | Xie et al. / CVPR 2019 | 深度展开代表作标准目录、MATLAB 退化生成与 Python 训练/测试对接 |
| 选读 | [Fusformer 官方仓库](https://github.com/JFHu/Fusformer) | Hu et al. / IEEE TGRS 2022 | 对照高光谱 Transformer 融合开源仓库的数据流与配置文件写法 |
| 选读 | [MST 工具箱（含 MST / CST / DAUHST）](https://github.com/caiyuanhao1998/MST) | Cai et al. / NeurIPS 2022 | 学习多模型共享同一套 `option.py / data_loader / eval` 的顶会级工程架构 |
| 选读 | [DAUHST 论文（arXiv:2205.10102）](https://arxiv.org/abs/2205.10102) | Cai et al. / NeurIPS 2022 | 结合“退化感知展开 + Transformer”理解第 2 个 SOTA 仓库复现要点 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：复现顶会开源仓库就像**按米其林食谱复刻一道菜**。大多数人翻车不是因为灶具（GPU）不好，而是“配料口径”全乱了——食谱写的“一勺”是 `15 mL` 汤匙，你用的是 `5 mL` 茶匙（`MAX=1.0` vs `MAX=gt.max()`）；食谱用的面粉是按重量算的，你把面粉和糖装反了罐子（HDF5 读取漏转置 `(H, W, B) ↔ (W, H, B)`）；甚至少放了两味调料（`strict=False` 静默漏载权重）却以为照做完了。
- **量化失效反例（同一张预测图，不同口径相差 15 dB）**：在今天运行的 [day29_sota_repo_repro_audit.py](../hsi_msi_fusion/code/day29_sota_repo_repro_audit.py) 中，完全相同的预测结果 `pred`：
  - 正确口径 `mPSNR (MAX=1.0)` = **`33.76 dB`**；
  - 误用 `gPSNR` = **`33.23 dB`**（`-0.53 dB`）；
  - 误用 `MAX=gt.max()=0.68` = **`30.41 dB`**（**`-3.35 dB`**，直接从 SOTA 跌成三流基线！）；
  - HDF5 漏转置 `(H, W, B) → (W, H, B)` = **`18.57 dB`**（直接暴跌 **`-15.19 dB`**！）。

<div class="il-tabs" data-title="顶会 HSI-MSI 开源仓库复现三大高频暗坑拆解">
<section data-tab="坑 1：MATLAB vs Python 数据轴序与类型">

- **轴序差异**：MATLAB 默认列主序 `(H, W, B)`；`.mat` v7.3（HDF5）被 Python `h5py` 读取后会变成反向 `(B, W, H)`，若只做了 `transpose(1, 2, 0)` 而未交换 `H/W`，就会得到静默转置图（实测掉 **15.19 dB**）。
- **数据类型与范围**：MATLAB `.mat` 常存 `float64`，而 CAVE 原始 PNG 为 `uint16 (0~65535)`；必须显式转为 `np.float32` 并固定统一缩放分母（`65535.0` 或全局最大值）。

</section>
<section data-tab="坑 2：评价指标口径与单位换算">

- **`mPSNR` vs `gPSNR`**：由 Jensen 不等式，波段误差不均匀时恒有 `mPSNR >= gPSNR`；论文表格务必确认是逐波段平均还是全局 MSE。
- **`data_range` (`MAX`) 口径**：`MAX=1.0` 与 `MAX=gt.max()` 的精确数学差值为 $20\log_{10}(\max(Z))$，当场景偏暗（`max=0.68`）时直接差 **`-3.35 dB`**！
- **`SAM` 单位**：弧度（`0.1590 rad`）与角度（`9.107°`）相差 $180/\pi \approx 57.296\times$。

</section>
<section data-tab="坑 3：权重加载与多卡前缀陷阱">

- **DataParallel 前缀**：多卡保存的权重键名常带 `module.` 前缀，单卡加载前需 `k.removeprefix("module.")`。
- **静默漏载灾难**：如果为了图省事写 `model.load_state_dict(ckpt, strict=False)`，当网络变量改名（如 `temp → scale`）或输出通道不匹配时，模型会用随机初始化继续推理，结果完全失真。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

##### 2.1 `MAX` 口径与 `per-scene max` 归一化的精确对数偏差推导
设真实高光谱立方体 $Z$ 与预测 $\hat{Z}$ 在固定全局尺度（`MAX = 1.0`）下的单波段均方误差为 $\text{MSE}_b = \frac{1}{HW}\|Z_b - \hat{Z}_b\|_F^2$，场景峰值为 $M = \max(Z) \in (0, 1]$。

1. **当评测函数把 `data_range` 改为 $M$ 时**：
   $$
   \text{PSNR}_b(M) = 10\log_{10}\frac{M^2}{\text{MSE}_b} = 10\log_{10}\frac{1^2}{\text{MSE}_b} + \underbrace{20\log_{10} M}_{\text{精确偏移项 } \Delta_{\text{PSNR}}}
   $$

2. **当预处理对每景图像单独做 `Z / M` 且预测按同系数缩放 `Z_hat / M` 时**：
   $$
   \text{MSE}_b^{\text{norm}} = \frac{\text{MSE}_b}{M^2} \implies \text{PSNR}_b^{\text{norm}}(1.0) = 10\log_{10}\frac{1}{\text{MSE}_b / M^2} = \text{PSNR}_b(1.0) + 20\log_{10} M
   $$
   **关键结论**：这两种操作在数学上**完全等价**，都会引入严格等于 $\Delta_{\text{PSNR}} = 20\log_{10} M$ 的系统偏差！

   - 若某场景暗场 $M = 0.68$，则 $\Delta_{\text{PSNR}} = 20\log_{10}(0.68) = \mathbf{-3.35\text{ dB}}$；
   - 反之，若某论文只对 `gt` 做了 `Z / max(Z)` 却仍沿用旧口径误差，或将原本 `0~255` 范围错配，跨论文抄数字将完全失去公平性。

##### 2.2 `mPSNR` 与 `gPSNR` 的 Jensen 不等式证明
令函数 $f(u) = -\log_{10}(u)$。由于 $f''(u) = \frac{1}{u^2 \ln 10} > 0$，$f(u)$ 为**严格凸函数**。由 Jensen 不等式：

$$
\text{mPSNR} = \frac{1}{B}\sum_{b=1}^{B} \bigl(20\log_{10} M + 10 f(\text{MSE}_b)\bigr) \;\ge\; 20\log_{10} M + 10 f\!\left(\frac{1}{B}\sum_{b=1}^{B}\text{MSE}_b\right) = \text{gPSNR}
$$

仅当所有波段的 MSE 完全相等时取等号；真实高光谱图像亮/暗波段信噪比差异显著，因此 **`mPSNR` 恒大于 `gPSNR`**。

**复现核心符号与口径对照表**：

| 符号 / 配置项 | 常见差异写法 | 风险等级 | 复现对齐标准 |
| :--- | :---: | :---: | :--- |
| `data_range` (`MAX`) | `1.0` vs `gt.max()` vs `255.0` | 极高（可差 3~5+ dB） | 必须在实验表表头显式标注 `MAX` |
| `PSNR` 聚合方式 | `mPSNR`（逐波段）vs `gPSNR`（全局） | 高（差 0.3~1.5 dB） | 优先与对比基线共享同一评测函数 |
| `SAM` 单位 | `deg` vs `rad` | 极高（差 57.30×） | 统一输出角度制并写明 `(deg)` |
| `state_dict` 加载 | `strict=False` vs 严格预检 | 极高（静默随机权） | 先剥离 `module.`，再断言 100% 匹配 |

<details class="il-fold">
<summary>展开微型数值手算例：用 2 个波段验证 Jensen 不等式与 MAX=0.68 偏移</summary>

设 `B = 2`，两波段 MSE 分别为 $\text{MSE}_1 = 0.0001$（PSNR = `40.00 dB`）与 $\text{MSE}_2 = 0.0016$（PSNR = `27.96 dB`）：

1. **逐波段平均 `mPSNR (MAX=1.0)`**：$(40.00 + 27.96) / 2 = \mathbf{33.98\text{ dB}}$；
2. **全局 `gPSNR (MAX=1.0)`**：$\overline{\text{MSE}} = (0.0001 + 0.0016)/2 = 0.00085 \implies 10\log_{10}(1/0.00085) = \mathbf{30.71\text{ dB}}$（比 `mPSNR` 低 **3.27 dB**！）；
3. **改用 `MAX = 0.68`**：$\Delta = 20\log_{10}(0.68) = \mathbf{-3.35\text{ dB}}$，于是 `mPSNR(0.68)` 直接跌到 **`30.63 dB`**！
4. **肉眼可验证的结论**：只需不统一波段聚合和 `MAX` 口径，同一模型就能写出从 `27.36` 到 `33.98 dB` 的巨大假差异。

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

<div class="il-stepper" data-title="复现第 2 个 HSI-MSI SOTA 开源仓库 5 步标准验收流">
<section data-step="1. 环境隔离与随机种子锁定">

新建独立 Conda 环境记录 `PyTorch / CUDA / SciPy / h5py` 版本；入口强制调用 `set_seed()`（锁定 `random / numpy / torch / cuDNN.deterministic` + `DataLoader worker_init_fn`）。

</section>
<section data-step="2. 目录对齐与配置抽离">

对照标准 5 层结构梳理仓库：`configs/`（退化核、波段数、数据集路径）、`data/`（读取与轴序断言）、`models/`、`utils/metrics.py`、`train.py / test.py`。

</section>
<section data-step="3. 数据读取与退化算子强校验">

抽 1 个样本打印 `(shape, dtype, min, max, mean)`，并用 `hsi_vis.py` 画出真彩色/伪彩色预览确认**未上下颠倒、未左右转置、未异常全黑**。

</section>
<section data-step="4. 预训练权重对齐与 0-Step 复现">

运行 `audit_state_dict_keys()`：剥离 `module.` 后核验 `missing=[]`、`shape_mismatch=[]` 且匹配率 **100%**；先跑作者权重 + 官方测试集，将指标对齐至 `±0.05 dB`。

</section>
<section data-step="5. 切换统一评测口径与记录基线表">

将作者模型接入本仓库 [train_eval_pipeline.py](../hsi_msi_fusion/code/train_eval_pipeline.py) 共享数据集与指标函数，把 `Params / FLOPs / mPSNR / gPSNR / SAM / ERGAS` 写入 [ablation_log.md](../hsi_msi_fusion/experiments/ablation_log.md)。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么“先跑官方权重对齐 test，再从头重训 train”？** 如果直接从头训 500 个 epoch 后发现指标低 2 dB，你根本分不清是学习率/种子问题、数据预处理问题还是评测口径问题；先对齐 0-Step 测试即可立刻排掉一半变量。
2. **为什么建议把 `hsi_msi_fusion/code/` 作为统一评测裁判层？** 所有外部开源仓库只负责导出标准预测立方体 `(H, W, B)`（`float32`, 同尺度），最终指标统一走一套审计过的 `metrics` 代码，彻底消灭跨仓库隐形口径差。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

```il-sim
{
  "title": "MAX 口径偏差与波段误差不均匀性交互沙盒",
  "subtitle": "拖动场景峰值 M = gt.max() 与波段噪声比，直观感受 mPSNR / gPSNR 口径分差",
  "params": [
    { "id": "M", "label": "场景峰值 M = gt.max()", "min": 0.30, "max": 1.00, "step": 0.02, "value": 0.68 },
    { "id": "k", "label": "亮/暗波段噪声倍率 k", "min": 1, "max": 8, "step": 1, "value": 4 }
  ],
  "metrics": [
    { "label": "MAX 口径偏移 20log₁₀(M) (dB)", "expr": "20 * log10(M)", "precision": 2, "highlight": true },
    { "label": "mPSNR - gPSNR (2波段模型, dB)", "expr": "10 * log10((1 + k^2) / (2 * k))", "precision": 2 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "场景峰值 x = gt.max()",
    "yLabel": "PSNR 偏差 (dB)",
    "xMin": 0.3,
    "xMax": 1.0,
    "steps": 14,
    "yMin": -11,
    "yMax": 1,
    "series": [
      { "label": "MAX=gt.max() 相对 MAX=1.0 偏差", "expr": "20 * log10(x)", "color": "#4f46e5" },
      { "label": "零偏差基准线 (0 dB)", "expr": "0", "color": "#10b981" }
    ]
  },
  "insights": [
    { "when": "M < 0.55", "text": "极暗场景警告：M < 0.55 时仅 MAX 口径不一致就能造成超过 5 dB 的假差异！" },
    { "when": "M < 0.85", "text": "常见高光谱场景区间（如 CAVE 室内暗场）：MAX 口径差高达 1.4~5.2 dB，对比表格必须写死 MAX=1.0。" },
    { "when": "M >= 0.85", "text": "高亮场景区：MAX 偏差较小，但仍需留意 mPSNR 与 gPSNR 在噪声不均匀波段间的 Jensen 差距。" }
  ]
}
```

---

#### 5. 决策级横评与工程避坑清单

| 仓库/对齐维度 | 粗放克隆即跑（反面示例） | 规范 5 层契约复现（推荐） |
| :--- | :---: | :---: |
| **环境与种子** | 默认全局环境，不设 worker seed | 独立环境 + `set_seed()` + `worker_init_fn` |
| **数据与轴序** | 不画图直接喂给网络 | 打印 shape/min/max + `hsi_vis.py` 肉眼核验朝向 |
| **权重加载** | `load_state_dict(..., strict=False)` | 剥离 `module.` + `audit_state_dict_keys()` 100% 校验 |
| **评测口径** | 各自调仓库自带 `metrics.py` | 统一裁判层，显式写明 `MAX / mPSNR / SAM(deg)` |
| **排错耗时** | 训几天才发现低 3 dB，盲目调参 | **30 分钟内**定位并清零 90% 隐形差异 |

**5 条高频工程避坑清单**：
1. **❌ 把 `strict=False` 当作万能加载开关** → **✅ 强制核验 `missing=[]`、`shape_mismatch=[]`**，确实存在多余缓冲键时才显式白名单忽略。
2. **❌ `h5py` 读取 `.mat` v7.3 立方体后不验证空间朝向** → **✅ 抽样画伪彩色 + 叠加原图核对角点**；注意单秩合成数据里 `SAM` 对空间转置不敏感（今天实测转置后 `SAM` 仍为 `9.107°`！），必须同时看 `mPSNR / SSIM` 和视觉图。
3. **❌ 混用 `MAX=1.0` 和 `MAX=gt.max()` 写横向对比表** → **✅ 强制统一 `MAX=1.0` 并在表注标清 `mPSNR / gPSNR / SAM(deg) / ERGAS(r)`**。
4. **❌ 忽略 `DataLoader(num_workers>0)` 的多进程独立 RNG** → **✅ 绑定 `worker_init_fn` 与 `torch.Generator`**，确保数据打乱顺序可复现。
5. **❌ 跨仓库直接抄论文数字而不跑统一测试脚本** → **✅ 哪怕只拿作者预训练权重，也要在你的统一 `test` 脚本上重新算一遍同口径表。**

> **前沿延展**：明天（Day 30）我们将系统拆解高光谱融合的各类损失函数（`L1 / Charbonnier / 1-cos(SAM) / 梯度 / FFT`）及其梯度平衡规律，直接服务于你在已跑通的 SOTA 仓库上做第一轮可验证改进。

---

### 1.2 代码实践 / 实验现象

完整可运行源码已落盘：[day29_sota_repo_repro_audit.py](../hsi_msi_fusion/code/day29_sota_repo_repro_audit.py)（零外网依赖，仅用 Python 标准库 + NumPy）。

#### 核心权重预检片段解读
```python
def audit_state_dict_keys(model_keys, ckpt_keys):
    normalized = {k.removeprefix("module."): v for k, v in ckpt_keys.items()}
    missing = sorted(k for k in model_keys if k not in normalized)
    unexpected = sorted(k for k in normalized if k not in model_keys)
    shape_mismatch = sorted(
        (k, model_keys[k], normalized[k])
        for k in model_keys
        if k in normalized and model_keys[k] != normalized[k]
    )
    matched = len(model_keys) - len(missing) - len(shape_mismatch)
    return {"matched": matched, "missing": missing, "unexpected": unexpected, "shape_mismatch": shape_mismatch}
```

#### 真实运行结果表（`D:\software_env\anaconda3\python.exe hsi_msi_fusion\code\day29_sota_repo_repro_audit.py`）

| 审计项目 | 对照组 / 正确口径 | 踩坑组 / 差异口径 | 实测分差与诊断结论 |
| :--- | :---: | :---: | :--- |
| **`mPSNR` vs `gPSNR`** | `33.76 dB` | `33.23 dB` | **`-0.53 dB`**（Jensen 不等式严格成立） |
| **`MAX=1.0` vs `MAX=gt.max()`** | `33.76 dB` | `30.41 dB` | **`-3.35 dB`**（精确等于 $20\log_{10} 0.68$） |
| **`per-scene max` 归一化** | `33.76 dB` | `30.41 dB` | **`-3.35 dB`**（与改 `MAX` 数学等价） |
| **`SAM` 单位差异** | `9.107 deg` | `0.1590 rad` | 相差 **`57.30×`** |
| **HDF5 轴序漏转置** | `33.76 dB / 9.107°` | `18.57 dB / 9.107°` | **`-15.19 dB`**（且暴露纯低秩测试图对 SAM 盲区） |
| **`state_dict` 权重预检** | 期望 `5/5 (100%)` | 实测 `3/5 (60.0%)` | 捕获改名键 `temp→scale` 与波段数不匹配 `(31 vs 128)` |

#### 明确实验边界
1. 脚本使用含非均匀波段噪声的合成立方体演示 4 类口径差与键名预检，不冒充外部 SOTA 仓库在真实 CAVE / PaviaU 上的最终榜单分数。
2. 实际拉取外部仓库（如 `MHF-net` / `MST` / `Fusformer`）时，还需补充核对具体 PyTorch/CUDA 版本算子兼容性、混合精度溢出与 `Overlap-Add` 切块拼接缝。

---

#### 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "某 CAVE 测试场景的峰值 gt.max() = 0.68，如果把评测函数里的 data_range 从 1.0 改成 gt.max()，mPSNR 会如何变化？",
      "options": [
        "完全不变",
        "下降 20·log₁₀(0.68) ≈ -3.35 dB",
        "上升 +3.35 dB"
      ],
      "answer": 1,
      "explain": "PSNR = 10·log10(MAX^2 / MSE)，MAX 从 1.0 变为 0.68 时精确偏移为 20·log10(0.68) = -3.35 dB。"
    },
    {
      "q": "为什么在复现外部 PyTorch 仓库时应尽量避免直接 load_state_dict(ckpt, strict=False)？",
      "options": [
        "因为 strict=False 会让 GPU 显存翻倍",
        "因为变量改名或通道数不匹配时它会静默跳过，用随机初始化权重跑出失真结果",
        "因为 strict=False 不支持加载 float32 参数"
      ],
      "answer": 1,
      "explain": "只有剥离 module. 前缀并显式检查 missing / unexpected / shape_mismatch 全部符合预期，才能确保权重真正对齐。"
    },
    {
      "q": "在今天的实测中，把预测图做空间转置 (H,W,B) -> (W,H,B) 后，mPSNR 暴跌 15.19 dB，但为什么 SAM 仍停留在 9.107°？",
      "options": [
        "因为 SAM 公式里没有使用空间像素",
        "因为合成场景是 rank-1（所有像素归一化光谱方向相同），空间交换不改变像素光谱夹角",
        "因为 numpy.transpose 自动修复了光谱"
      ],
      "answer": 1,
      "explain": "这提醒我们单一指标或过于简单的合成测试图存在盲区，复现验收必须同时看空间指标、光谱指标和伪彩色视觉图。"
    }
  ]
}
```

**3 道开放式费曼自测题**：
1. 拿到一个新的顶会 HSI-MSI 开源仓库后，你打算按哪 5 个步骤验收它？为什么绝不能一上来就从头训练 500 个 epoch？
2. 请用你自己的话解释：为什么 `mPSNR >= gPSNR` 恒成立，以及在什么情况下两者相差会特别大？
3. 如果把今天的 `audit_state_dict_keys` 接到 Week 4 学过的 **双层 Reflection / 自动化复现助手** 中，它应该属于 L1 硬规则还是 L2 软评审？为什么？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① 锁环境与随机种子；② 理清 5 层目录与配置；③ 抽样验证数据 shape/dtype/min/max 与视觉朝向；④ 剥离 `module.` 做 `state_dict` 100% 匹配并先跑官方权重对齐测试集；⑤ 接入本地统一评测裁判层。直接从头重训会把代码bug、超参问题和口径问题混成一团，极难排查。
2. **第 2 题要点**：由函数 $f(u)=-\log_{10}(u)$ 的严格凸性与 Jensen 不等式可知逐波段求 PSNR 再平均一定 $\ge$ 先平均 MSE 再求 PSNR；当不同波段误差方差差异悬殊（如暗波段噪声极小、亮波段噪声很大）时差距最大。
3. **第 3 题要点**：明确属于 **L1 确定性硬规则**——键名缺失、多余与形状冲突都是可 100% 精确判定的客观事实，零 Token 成本、零幻觉，拥有一票否决权。

</details>

## 2. 费曼复盘

<!-- 在此用自己的话记录今日 3 个核心收获与 1 个易踩坑点 -->

## 3. 今日知识卡片预览

<!-- 卡片出图后由 codex_note_to_cards.md 流程自动回写，并将 hasCards 改为 true -->

## 4. 今日总结与思考

- **底层脉络收束**：
- **延伸思考与联想**：
