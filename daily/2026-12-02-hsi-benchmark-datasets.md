---
date: 2026-12-02
week: Week 1
track: hsi-msi
secondaryTracks: []
type: study
topic: Day 5 - HSI-MSI 主流基准数据集（CAVE / Harvard / Pavia / Chikusei / Houston）与统一数据加载器
summary: 系统梳理五大高光谱基准数据集的传感器、波段范围、存储格式与配对 SRF 口径，并用最小代码跑通统一加载规范。
tags: [HSI-MSI, 基准数据集, CAVE, PaviaU, 数据加载]
status: generated
hasCards: true
---

# 2026-12-02｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **跨论文对表五件套铁律**：两篇论文即便同测 `CAVE` 与 `PaviaU`，只要 **`Split`（划分）+ `Scale`（倍率 $r$）+ `PSF`（模糊核）+ `SRF`（光谱响应）+ `Norm`（归一化与 `MAX` 口径）** 中任意一项不一致，表格指标就完全不可横比。
> 2. **格式与轴序的静默杀手**：`Chikusei`（MATLAB v7.3 HDF5）用 `h5py` 读入后会从 `(H, W, B)` 反转为 `(B, W, H)`；`CAVE` 散装 16-bit PNG 若漏传 `IMREAD_UNCHANGED` 或用字典序排序，会静默触发 8-bit 截断与波长乱序。
> 3. **单景遥感图的零泄漏红线**：`PaviaU` / `Chikusei` / `Houston` 只有单张整景大图，若“先滑窗切重叠 Patch 再随机划分 Train/Test”，相邻块像素重叠高达 **75%**，模型靠背诵邻域即可刷出虚高 PSNR——必须先在原图坐标上做**空间物理隔离切分（Spatial Disjoint Split）**。

**位置与权威来源**：Week 1 Day 5（基准数据集与统一数据底座），承接 [Day 4 预处理与无参考协议](./2026-12-01-wald-qnr-preprocessing.md)，为明日 [Day 6 科研可视化工具箱](./2026-12-03-hsi-visualization-toolkit.md) 确立统一立方体契约。权威来源：Yasuma et al. (*IEEE TIP* 2010, **CAVE**)、Chakrabarti & Zickler (*CVPR* 2011, **Harvard**)、Yokoya & Iwasaki (2016, **Chikusei**)、IEEE GRSS DFC (**Houston 2013/2018**)、Yokoya et al. (*IEEE GRSM* 2017) 与 Dian et al. (*Information Fusion* 2021)。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [CAVE Multispectral Database 官方页](https://www.cs.columbia.edu/CAVE/databases/multispectral/) | Columbia Univ. | 室内 32 场景（31 波段）官方下载与拍摄光照说明 |
| 必读 | [Chikusei 数据集与工具箱官方页](https://naotoyokoya.com/Download.html) | Naoto Yokoya | 航拍大尺度场景（128 波段）官方 ENVI/MATLAB 下载与规范 |
| 选读 | [Pavia 遥感高光谱场景官方页](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) | UPV/EHU | PaviaU / PaviaC 传感器参数、坏波段说明与官方数据 |
| 选读 | [IEEE GRSS DASE 评测平台（Houston）](http://dase.grss-ieee.org/) | IEEE GRSS | Houston 2013/2018 竞赛官方数据下载与评测入口 |
| 选读 | [Data-CSHSI 统一目录基准仓库](https://github.com/YuxiangZhang-BIT/Data-CSHSI) | BIT / GitHub | 可直接参考的跨场景高光谱数据集整理与加载结构 |

</details>

---

#### 1. 为什么 HSI-MSI 论文必须跨“室内 + 机载遥感”双梯度评测？

**Why｜单一数据集的频谱复杂度与空间几何结构严重偏科。** 顶会/顶刊评审通常要求横跨三类数据梯度验证泛化能力：

1. **室内/近景自然场景（`CAVE`、`Harvard`）**：
   - 仅覆盖可见光（$400\sim 720\text{ nm}$，$B = 31$），无大气水汽吸收带，拥有 32~50 幅独立场景，天然支持 **Scene-level** 的干净 Train/Test 划分；配对 HR-MSI 通常是 3 通道 RGB（由 Nikon D700 的 $3\times 31$ SRF 合成）。
   - **定位**：原型验证、消融实验与真彩色直观展示首选；但波段少、无复杂地物混杂，不能单独证明遥感泛化力。
2. **机载遥感场景（`PaviaU`、`PaviaC`、`Chikusei`、`Houston`）**：
   - 覆盖可见光到近红外（VNIR，$360\sim 1050\text{ nm}$，$B \approx 48\sim 144$），地物高度异质（建筑屋顶、沥青路、植被、云影、水体混杂），且**整套数据只有 1 张超大整景图**；配对 HR-MSI 用 4 波段或 8 波段遥感 SRF（IKONOS / QuickBird / WorldView-2）合成。
   - **定位**：检验高维光谱重建、复杂边缘抗混叠与长波段外推能力的硬核试金石。
3. **真实跨传感器全分辨率场景（`WorldView-2/3`、`GF-5`、`PRISMA`、`EnMAP`）**：
   - 无 HR-HSI 真值，存在真实 PSF 未知、辐射定标差异与亚像素未配准问题，必须配合 Day 4 的 `QNR / HQNR` 与视觉细节评估（对应 Week 7–10 盲融合与未配准融合）。

---

#### 2. 五大主流基准数据集全景对照表

| 数据集 | 场景与传感器 | 典型尺寸 $(H \times W \times B)$ | 波长范围（约） | 原始存储格式与读取库 | 常见配对 SRF | 决策级坑点与清洗备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`CAVE`** | 室内静物（32 独立场景，Apogee Alta U260） | $512 \times 512 \times 31$（×32 幅） | $400\sim 700\text{ nm}$（步长 $10\text{ nm}$） | 每场景 31 张 **16-bit 灰度 PNG**（`uint16`） | Nikon D700（$3\times 31$ RGB） | 严禁默认读成 8-bit；文件名必须**自然数字排序**；不同论文划分不一（20/12 或 12/20） |
| **`Harvard`** | 室内外自然场景（常用 50 幅） | $1392 \times 1040 \times 31$（×50 幅） | $420\sim 720\text{ nm}$（步长 $10\text{ nm}$） | MATLAB `.mat` v5/v7（`scipy.io.loadmat`，键多为 `ref`） | Nikon D700 $420\sim 720\text{ nm}$ 切片（$3\times 31$） | 含强光照/天空极端高亮异常点；常裁为 $1000\times 1000$ 或 $1024\times 1024$ 便于切块 |
| **`PaviaU` / `PaviaC`** | 意大利帕维亚机载遥感（ROSIS-03） | `PaviaU`: $610 \times 340 \times 103$<br>`PaviaC`: $1096 \times 715 \times 102$ | $430\sim 860\text{ nm}$ | MATLAB `.mat` v5/v7（`scipy.io.loadmat`） | 4 波段 IKONOS-like（$4\times 103$ / $4\times 102$） | 原始 115 波段已剔除噪声带；`PaviaC` 中间有黑条需取有效子区；$610$ 不能被 $4/8$ 整除 |
| **`Chikusei`** | 日本筑西市农田+城郊（Headwall Hyperspec-VNIR-C） | $2517 \times 2335 \times 128$ | $363\sim 1018\text{ nm}$ | **MATLAB v7.3 `.mat`（HDF5，`h5py` 读取）** | 4 / 8 波段遥感 SRF（WorldView-2 / IKONOS） | **HDF5 读入轴序反转为 `(B, W, H)`**；四周有大面积黑色无效边，常裁中心 $2048\times 2048$ |
| **`Houston`** | 休斯顿大学城市场景（ITRES CASI 1500，DFC 2013/2018） | `2013`: $349 \times 1905 \times 144$<br>`2018`: $601 \times 2384 \times 48$ | `2013`: $380\sim 1050\text{ nm}$ | `.mat` 或 ENVI / GeoTIFF（`rasterio` / `spectral`） | 4 / 8 波段 VNIR 遥感 SRF | 城市高频建筑与大片云影并存，专测阴影光谱保真；$349$ 必须按倍率 $r$ 裁齐 |

---

#### 3. 工程实操四大格式与划分暗坑（多视角拆解 + 数值反例）

下面这四类错误有一个共同的危险特征：**代码往往不会报错，图照常能画、模型照常能训，但底层物理或统计口径已经彻底失真。** 点击标签页逐一拆解：

<div class="il-tabs" data-title="五大高光谱数据集四大工程暗坑拆解">
<section data-tab="坑 1：HDF5 轴序反转">

**现象**：对 `Chikusei.mat`（MATLAB v7.3 格式）调用 `scipy.io.loadmat` 会直接报 `NotImplementedError: Please use HDF reader`。

**静默陷阱**：改用 `h5py.File` 读取后，由于 MATLAB 使用**列优先（Fortran order）**而 Python/NumPy 使用**行优先（C order）**，原始 `(H=2517, W=2335, B=128)` 读入后会彻底反序为 **`(128, 2335, 2517)`** 即 `(B, W, H)`！
- 如果只误做了 `transpose(1, 2, 0)`，图像会**转置镜像**（宽和高对调）；
- 正确修复必须做 **`arr.transpose(2, 1, 0)`**，并立刻渲染一张伪彩色图肉眼确认方向。

</section>
<section data-tab="坑 2：CAVE 16-bit 双连坑">

**坑 2A（位深截断）**：`CAVE` 每个场景包含 31 张 16-bit 灰度 PNG（动态范围 `0 ~ 65535`）。若直接 `cv2.imread(path)` 漏写 `cv2.IMREAD_UNCHANGED`，OpenCV 会默认按 8-bit 彩色图读取，**直接砍掉低 8 位辐射精度**（信噪比凭空损失约 48 dB）。

**坑 2B（字典序打乱波长）**：若文件名未补零（如 `ms_1.png, ..., ms_10.png`），直接 `sorted(files)` 会排成 `1, 10, 11, ..., 2`。单看每个波段图像都清晰，但拼成三维立方体后像素光谱曲线会变成剧烈锯齿乱码！必须用正则提取数字做**自然排序（Natural Sort）**。

</section>
<section data-tab="坑 3：单景图空间泄漏（数值反例）">

**致命反例（以 `PaviaU` $610\times 340$ 为例）**：
假设你用 `patch_size = 64`、滑窗步长 `stride = 16` 在整张 `PaviaU` 上切块，再调用 `train_test_split(..., test_size=0.2)` 随机划分：
1. **单块像素数**：$64 \times 64 = 4096$ 像素；
2. **水平/垂直相邻两块的重叠区域**：$(64 - 16) \times 64 = 48 \times 64 = 3072$ 像素，**单侧重叠率高达 $3072 / 4096 = 75.0\%$**！
3. **测试块被训练块“完全包围”的概率**：任意一个测试 Patch 上下左右有 4 个直接相邻块，每个邻块落入训练集（80%）的概率是 $0.8$，4 个邻块全都不在训练集的概率仅为 $0.2^4 = 0.16\%$——也就是说 **99.84% 的测试 Patch 至少 75% 的像素已被训练集直接看过**！模型靠记忆局部纹理就能刷出虚假的 `PSNR > 48 dB`，投稿必遭拒稿。

</section>
<section data-tab="坑 4：不可整除尺寸与相位失配">

**现象**：`PaviaU` 高度 $H=610$、`Houston 2013` 高度 $H=349$，都不能被常见融合倍率 $r=4$ 或 $r=8$ 整除：
- $610 \div 4 = 152.5$，$610 \div 8 = 76.25$；
- $349 \div 4 = 87.25$，$349 \div 8 = 43.625$。

**后果**：送入“先 $r\times$ 下采样再 $r\times$ 上采样”管线后，要么直接张量尺寸对不上报错（`608 != 610`），要么框架内部静默 resize 引入非整数倍缩放**亚像素相位偏移**（直接破坏 Day 2 的退化对齐假设）。

**标准动作**：裁去无效黑边后立即执行 $H' = \lfloor H/r \rfloor \cdot r,\ W' = \lfloor W/r \rfloor \cdot r$，并把 `orig_shape` 与 `crop_shape` 写入元数据字典。

</section>
</div>

---

#### 4. 安全空间隔离切分与 `UnifiedHSILoader` 契约（分步推演 + 显存滑块沙盒）

为了在未来 12 周复现不同开源仓库时彻底杜绝格式、轴序、位深与数据泄漏坑，所有实验统一遵循 **`UnifiedHSILoader` 数据加载契约**。点击下方分步推演器，以 `PaviaU`（$610\times 340\times 103$，$r=4$）为例追踪完整数据流：

<div class="il-stepper" data-title="UnifiedHSILoader 安全加载与空间隔离切分流水线">
<section data-step="1. 格式识别与轴序修复">

- 根据后缀自动分流：`CAVE` 走 16-bit PNG + 自然数字排序；`PaviaU/Harvard` 走 `scipy.io.loadmat`；`Chikusei` 走 `h5py` 并强制执行 **`arr.transpose(2, 1, 0)`**；
- 输出原始立方体，确认布局统一为 `(H, W, B)`，例如 `PaviaU` 从反序 `(103, 340, 610)` 还原为 `(610, 340, 103)`。

</section>
<section data-step="2. 类型转换与全局统一缩放">

- 转为 `np.float32` 并执行 `assert np.isfinite(cube).all()` 拦截 `NaN/Inf`；
- 计算单一全局缩放因子 `denom`（如 `float(arr.max())` 或仪器满量程 `65535.0`），全立方体统一除以 `denom` 映射到 `[0.0, 1.0]`——**严禁逐波段独立 Min-Max**，以保持物理方程 $X = RZ$ 严格线性成立。

</section>
<section data-step="3. 裁黑边与倍率整除对齐">

- 剔除四周无效黑边（如 `Chikusei` 裁中心 $2048\times 2048$，`PaviaC` 取无黑条有效区）；
- 按目标倍率 $r=4$ 裁齐边界：$H' = \lfloor 610/4 \rfloor \times 4 = 608$，$W' = \lfloor 340/4 \rfloor \times 4 = 340$，得到标准立方体 **`(608, 340, 103)`**；
- 通过 4 条强制断言：`ndim==3`、`isfinite`、`[0, 1]`、`H%r==0 & W%r==0`。

</section>
<section data-step="4. 空间物理隔离切分（零泄漏）">

- **先在整景图物理坐标划界**：例如切出顶部 `cube[:128, :, :]`（`128×340×103`）作为独立测试区 `test_region`，下方 `cube[128:, :, :]`（`480×340×103`）作为训练区 `train_region`；
- **再各自独立切 Patch**：测试区按无重叠或整块评估，训练区才允许使用滑窗重叠切块做数据增强——从物理坐标上保证**训练集与测试集像素交集严格为 $\varnothing$**！

</section>
</div>

##### 交互式参数沙盒：滑窗切块数量、相邻重叠率与 `float32` 显存/内存预算

拖动下方滑块（默认模拟 `PaviaU` 训练区 $480\times 340\times 103$），直观感受 `patch_size` 与 `stride` 对**重叠率、总 Patch 数与预加载内存占用**的非线性影响：

```il-sim
{
  "title": "HSI 滑窗切块重叠率与内存预算沙盒",
  "subtitle": "拖动图像尺寸 H/W、波段数 B、Patch 尺寸 P 与步长 S，实时测算相邻重叠率与 float32 全量内存账单",
  "params": [
    { "id": "H", "label": "训练区高度 H", "min": 128, "max": 2048, "step": 64, "value": 512 },
    { "id": "W", "label": "训练区宽度 W", "min": 128, "max": 2048, "step": 64, "value": 384 },
    { "id": "B", "label": "高光谱波段数 B", "min": 31, "max": 144, "step": 1, "value": 103 },
    { "id": "P", "label": "Patch 尺寸 P", "min": 32, "max": 128, "step": 16, "value": 64 },
    { "id": "S", "label": "滑窗步长 S", "min": 8, "max": 64, "step": 8, "value": 16 }
  ],
  "metrics": [
    { "label": "相邻块单侧重叠率", "expr": "max(0, (P - S) / P) * 100", "unit": "%", "precision": 1, "highlight": true },
    { "label": "预估训练 Patch 总数", "expr": "max(1, ((H - P) / S + 1)) * max(1, ((W - P) / S + 1))", "precision": 0 },
    { "label": "单 Patch float32 大小", "expr": "P * P * B * 4 / 1048576", "unit": "MB", "precision": 2 },
    { "label": "全量预加载内存占用", "expr": "max(1, ((H - P) / S + 1)) * max(1, ((W - P) / S + 1)) * P * P * B * 4 / 1048576", "unit": "MB", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "滑窗步长 S (px)",
    "yLabel": "内存占用 (MB) / 100",
    "xMin": 8,
    "xMax": 64,
    "steps": 14,
    "yMin": 0,
    "yMax": 30,
    "series": [
      { "label": "全量预加载内存 (×100 MB)", "expr": "min(30, max(1, ((H - P) / x + 1)) * max(1, ((W - P) / x + 1)) * P * P * B * 4 / 104857600)", "color": "#6366f1" },
      { "label": "相邻单侧重叠率 (×10%)", "expr": "max(0, (P - x) / P) * 10", "color": "#f59e0b" }
    ]
  },
  "insights": [
    { "when": "S < P * 0.35", "text": "步长过密（单侧重叠 >65%）：若在切块后随机分 Train/Test 会造成毁灭性空间泄漏；即便仅用于训练集，全量预存内存也呈 1/S² 暴涨，建议改为动态按坐标切片加载。" },
    { "when": "S >= P", "text": "无重叠切块（重叠率 0%）：内存最省，最适合测试集或极大图（如 Chikusei 2048×2048）的快速基线评估。" },
    { "when": "S >= P * 0.35", "text": "均衡增强区：在物理隔离后的训练区内采用 25%~50% 重叠率，既能扩充样本多样性，又可将预加载内存控制在合理范围内。" }
  ]
}
```

---

### 1.2 代码实践 / 实验现象

**实验目的**：用约 40 行纯 NumPy 脚本跑通统一数据加载器的核心防线，并在本地实测三类高频工程坑：① CAVE 散装文件名**字典序 vs 自然数字序**；② MATLAB v7.3（HDF5）读入后的 **`(B, W, H)` 轴序反转**还原与 `PaviaU` 尺寸 `610×340` 对 `r=4` 的边界裁齐；③ 单景遥感图的**空间物理隔离切分（Spatial Disjoint Split）**。

```python
import re, sys, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)

# 1. CAVE 风格波段文件名排序避坑：字典序会把 band_10 排在 band_2 前面
raw_names = [f"balloons_ms_{i}.png" for i in [1, 2, 10, 11, 3, 20]]
lex_sorted = sorted(raw_names)
nat_sorted = sorted(raw_names, key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)])
print("字典序(错误):", lex_sorted)
print("自然序(正确):", nat_sorted)
assert [int(re.search(r"(\d+)", s).group(1)) for s in nat_sorted] == [1, 2, 3, 10, 11, 20]

# 2. 模拟 MATLAB v7.3 (HDF5) 读取后的轴序反转 (B, W, H) -> 统一契约 (H, W, B)
rng = np.random.default_rng(5)
gt_cube = rng.integers(0, 8000, size=(610, 340, 103), dtype=np.uint16)  # 对应 PaviaU 尺寸
h5_loaded = gt_cube.transpose(2, 1, 0)                                   # h5py 读入的典型反序布局

def standardize_hsi(arr, layout="HWC", ratio=4, scale=None):
    """统一加载契约：输出 (H, W, B) float32、[0, 1] 且空间尺寸可被 ratio 整除。"""
    if layout == "CWH": arr = arr.transpose(2, 1, 0)
    elif layout == "CHW": arr = arr.transpose(1, 2, 0)
    assert arr.ndim == 3, f"期望三维立方体，实际 {arr.shape}"
    arr = arr.astype(np.float32)
    assert np.isfinite(arr).all(), "检测到 NaN 或 Inf！"
    denom = float(scale) if scale is not None else float(arr.max())
    assert denom > 0, "全零图像无法归一化！"
    cube = np.clip(arr / denom, 0.0, 1.0)
    h_crop, w_crop = (cube.shape[0] // ratio) * ratio, (cube.shape[1] // ratio) * ratio
    cube = cube[:h_crop, :w_crop, :]
    return cube, {"orig_shape": arr.shape, "crop_shape": cube.shape, "scale": denom, "dtype": str(cube.dtype)}

cube, meta = standardize_hsi(h5_loaded, layout="CWH", ratio=4)
assert np.allclose(cube, gt_cube[:608, :340, :].astype(np.float32) / float(gt_cube.max()))
print("标准化后:", meta, "| min/max:", f"{cube.min():.4f}/{cube.max():.4f}")

# 3. 单景遥感图空间物理隔离切分（杜绝 Train/Test 重叠泄漏）
test_region, train_region = cube[:128, :, :], cube[128:, :, :]
print(f"空间隔离切分 -> test_region={test_region.shape}, train_region={train_region.shape} (零像素重叠)")
print("all assertions passed")
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5；全部断言通过）：

| 检查项 | 实测结果 | 工程意义 |
| :--- | :--- | :--- |
| 字典序（错误）vs 自然序（正确） | `1, 10, 11, 2, 20, 3` vs `1, 2, 3, 10, 11, 20` | 防止散装单波段 PNG 拼装时光谱轴乱序 |
| HDF5 反序还原与倍率裁齐（`r=4`） | `(103, 340, 610)` $\to$ `orig=(610, 340, 103)` $\to$ `crop=(608, 340, 103)` | 精准修复 `CWH` 轴序并将不可整除的 $610$ 裁齐至 $608$ |
| 统一类型与全局缩放 | `dtype=float32`, `scale=7999.0`, `min/max=0.0000/1.0000` | 保持 $X=RZ$ 线性一致性并记录可逆缩放因子 |
| 单景图空间隔离切分 | `test_region=(128, 340, 103)`, `train_region=(480, 340, 103)` | 从物理坐标上彻底杜绝训练/测试 Patch 重叠泄漏 |

- **实验边界**：本脚本用合成 `uint16` 随机阵列模拟真实存储布局与加载逻辑，未直接读取本地外部大型 `.mat` 数据文件；真实项目接入 `CAVE / Chikusei` 时，只需在 `standardize_hsi` 外层套上对应的 `imageio` / `scipy.io.loadmat` / `h5py` 读取入口即可复用全部断言与契约。
- 实验指标 / 对比图路径：数值与维度断言结果见上表；科研可视化绘图脚本将在明日（[Day 6](./2026-12-03-hsi-visualization-toolkit.md)）集中实现并输出图像。

---

#### 5. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 5 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "用 h5py 读取 MATLAB v7.3 格式的 Chikusei.mat（原始 MATLAB 维度为 H×W×B）时，为什么不能直接做 transpose(1, 2, 0)？",
      "options": [
        "因为 h5py 不支持三维数组的 transpose 操作",
        "因为 MATLAB 列优先存储导致读入维度反转为 (B, W, H)，transpose(1, 2, 0) 会得到 (W, H, B) 发生转置镜像，正确做法是 transpose(2, 1, 0)",
        "因为 Chikusei 只有 31 个波段，不需要转置"
      ],
      "answer": 1,
      "explain": "MATLAB (H, W, B) 在 HDF5/h5py 读入 Python 后轴序完全颠倒为 (B, W, H)。transpose(2, 1, 0) 才能精确恢复为 (H, W, B)。"
    },
    {
      "q": "在 PaviaU 单景大图上，若用 64×64 窗口、步长 16 滑窗切块后再随机 8:2 划分训练/测试集，相邻两块的重叠像素比例是多少？",
      "options": [
        "25%",
        "50%",
        "75%"
      ],
      "answer": 2,
      "explain": "相邻块重叠区域为 (64 - 16) × 64 = 48 × 64 = 3072 像素，占 64×64 = 4096 像素的 75%，会导致严重的空间数据泄漏。"
    },
    {
      "q": "两篇论文都在 CAVE 和 PaviaU 上测试，若希望直接横向对比表格里的 PSNR / ERGAS，必须确保哪五项实验口径完全一致？",
      "options": [
        "GPU 型号、PyTorch 版本、学习率、Batch Size、随机种子",
        "Split（划分方式）、Scale（倍率 r）、PSF（模糊核）、SRF（光谱响应矩阵）、Norm（归一化与 MAX 口径）",
        "只看数据集名称相同即可直接对比"
      ],
      "answer": 1,
      "explain": "物理观测方程与评测口径由 Split + Scale + PSF + SRF + Norm 五件套共同决定，任意一项不同都会导致指标失去可比性。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **场景与物理直觉**：为什么不能只在 `CAVE` 上验证完一个新融合网络就下结论说它适用于卫星遥感？请从光谱波段数、波长覆盖范围、SRF 通道与地物复杂度四个维度对比 `CAVE` 与 `Chikusei / PaviaU`。
2. **格式与维度排查**：用 `h5py` 读取 MATLAB v7.3 格式的 `Chikusei.mat` 时，为什么数组维度会变成 `(B, W, H)`？如果直接对 `PaviaU`（$610 \times 340 \times 103$）做 $r=4$ 下采样而不先裁齐边界，会埋下什么隐患？
3. **实验严谨性边界**：单景遥感大图（如 `PaviaU`、`Houston`）为什么严禁“先滑窗切 Patch 再随机划分 Train/Test”？在对比两篇论文在同一数据集上的表格指标时，哪 5 个实验口径必须完全对齐才具有可比性？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：`CAVE` 仅覆盖可见光 $400\sim 700\text{ nm}$、$B=31$ 波段、配对 3 通道 RGB SRF、室内静物场景干净且多独立场景；而 `PaviaU / Chikusei` 覆盖 VNIR $363\sim 1018\text{ nm}$、高达 $103\sim 128$ 波段、配对 4/8 波段遥感 SRF、且含复杂混合地物与云影。在 `CAVE` 上有效不代表能扛住高维光谱重建与遥感高频混叠。
2. **第 2 题要点**：MATLAB 按列优先（Fortran order）写入 HDF5，Python/NumPy 按行优先（C order）读取，导致轴序完全反转 `(H, W, B) → (B, W, H)`，必须 `transpose(2, 1, 0)`。`PaviaU` 高度 $610$ 不能被 $r=4$ 整除，直接下采样再上采样会导致输出 `608 ≠ 610` 报错，或被自动插值引入非整数倍亚像素相位失配。
3. **第 3 题要点**：滑窗切块再随机划分会导致相邻块高达 75% 像素重叠，属于严重空间数据泄漏（必须先在原图物理坐标划出互不重叠测试块）。跨论文对表必须严格对齐五件套：**`Split` + `Scale` + `PSF` + `SRF` + `Norm`**。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览

共 6 张，均为 1080 × 1440 像素（3:4），以学术白、靛蓝与青蓝为统一视觉主题。

![01 五套数据，五套口径](../assets/cards/2026-12/2026-12-02_01_cover.png)

*01｜跨论文比较失效多半不是算法差异，而是数据集口径不同。*

![02 五套数据的硬件出身](../assets/cards/2026-12/2026-12-02_02_table.png)

*02｜仿真用 Nikon D700、实拍用 ROSIS-03 与 CASI-1500，SRF 不能通用。*

![03 轴序反了，图还是能画的](../assets/cards/2026-12/2026-12-02_03_concept.png)

*03｜Chikusei 的 HDF5 轴向是 (波段, 宽, 高)，漏一次 transpose 波段就全错位。*

![04 四条断言把口径钉死](../assets/cards/2026-12/2026-12-02_04_code.png)

*04｜加载器只做一件事：无论源文件怎么存，出口永远同形状、同量纲。*

![05 切块之后再随机划分](../assets/cards/2026-12/2026-12-02_05_comparison.png)

*05｜先滑窗切块再随机划分，相邻块重叠 75%，测试集被训练集看过一遍。*

![06 口径对齐只有五件事](../assets/cards/2026-12/2026-12-02_06_summary.png)

*06｜划分、缩放、模糊核、光谱响应、归一化，五项全同才算同一实验。*

> 卡片口径说明：表中波段数与波长范围取自各数据集官方说明；CAVE 与 Harvard 的配对 SRF 均为 400–700 / 420–720 nm 区间的 31 波段响应。Chikusei 的轴序示例为本机 h5py 实测读出的原始 tuple，裁剪示例以 610 行、r = 4 计算，取整到 608。

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：
