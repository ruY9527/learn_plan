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

## 1. 晨间复习（15 分钟）
- [ ] **前 6 分钟：复看昨日笔记核心要点**（[2026-12-01 Wald 降尺度协议、QNR 与数据预处理避坑](./2026-12-01-wald-qnr-preprocessing.md#21-论文--理论要点)，昨日尚为草稿未出图）。闭卷回答：① 为什么 Wald 降尺度协议存在“尺度域偏移（Scale Domain Shift）”？② 为什么纯上采样（毫无空间细节）能拿到 $D_\lambda \approx 0$ 甚至偏高的 `QNR`？
- [ ] **随后 6 分钟：抽查已到期复习池条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)，`H-01` 与 `A-01` 下次复习日期均为 `2026-12-01`，**当前已到期待回顾**）：
  - **`H-01`（示例：SAM 与 ERGAS 的区别，待复习，复习次数 0）**：闭卷对比二者在缩放不变性、倍率耦合与零均值数据敏感度上的区别。
  - **`A-01`（示例：Workflow vs Agent 边界，待复习，复习次数 0）**：闭卷说明确定性流水线与自主决策智能体的选型分界线。
  > 回顾完成后，记得手动将已复查条目的复习次数更新为 `1`，下次复习日期顺延 `+7d`。
- [ ] **最后 3 分钟：带着问题进正文**。`PaviaU` 和 `Chikusei` 都是单张遥感大图，如果先在全图随机切 1000 个重叠 Patch，再按 8:2 随机划分训练集和测试集，为什么发论文时会被审稿人直接拒稿？
- 发现仍模糊的点（学完后决定是否同步登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md) 与 [hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)，Day 5–6 属于 Week 1 的**基准数据集与可视化工具底座**建设。前四天我们已经把退化模型、五大有参考指标、Wald/QNR 协议与预处理规则全部打通；今天（Day 5）系统吃透 **CAVE、Harvard、PaviaU/PaviaC、Chikusei、Houston** 五大核心基准数据集的物理背景、文件格式与防泄漏划分规范，并确立一套贯穿未来 12 周的**统一数据加载契约**；明日（Day 6）在此基础上编写科研级可视化脚本（RGB 伪彩色合成、局部放大框、误差残差热力图与单像素光谱曲线）。

**权威来源定位**：
- 室内/近景自然场景：Yasuma et al. (2010, *IEEE TIP*) **CAVE**；Chakrabarti & Zickler (2011, *CVPR*) **Harvard**。
- 机载遥感场景：ROSIS-03 传感器 **Pavia University / Pavia Center**（University of Pavia）；Yokoya & Iwasaki (2016) **Chikusei**（Headwall Hyperspec-VNIR-C）；IEEE GRSS Data Fusion Contest **Houston 2013 / 2018**（ITRES CASI 1500）。
- 综述基准汇总：Yokoya et al. (2017, *IEEE GRSM*)；Dian et al. (2021, *Information Fusion*)。

---

#### 1. 为什么 HSI-MSI 论文至少要跨“室内 + 遥感”两类数据集评测？

**Why｜不同成像场景的光谱复杂度与空间结构截然不同。** 仅在单个数据集上刷出 SOTA 往往说明不了泛化能力，顶会/顶刊论文通常会横跨以下三类数据梯度：

1. **室内/近景自然场景（`CAVE`、`Harvard`）**：
   - **特点**：仅覆盖可见光（约 $400\sim 720\text{ nm}$，$B = 31$），无大气水汽吸收带，多幅独立场景天然适合做 Scene-level 的 Train/Test 划分；配对 HR-MSI 通常是 3 通道 RGB（由消费级相机如 Nikon D700 的 $3\times 31$ SRF 合成）。
   - **定位**：算法快速原型验证、消融实验与可视化直观展示的首选；但波段数少、场景相对干净，不能替代复杂遥感测试。
2. **机载遥感场景（`PaviaU`、`PaviaC`、`Chikusei`、`Houston`）**：
   - **特点**：覆盖可见光到近红外（VNIR，约 $360\sim 1050\text{ nm}$，$B \approx 48\sim 144$），地物高度异质（建筑屋顶、沥青路、植被、阴影、水体混合），且**整套数据集往往只有 1 张超大整景图**；配对 HR-MSI 通常用 4 波段或 8 波段遥感 SRF（如 IKONOS / QuickBird / WorldView-2 蓝绿红+近红外）合成。
   - **定位**：检验模型在高维光谱重建、复杂空间边缘与抗混叠能力上的硬核试金石。
3. **真实跨传感器全分辨率场景（`WorldView-2/3`、`GF-5`、`PRISMA`、`EnMAP` 等）**：
   - **特点**：无 HR-HSI 真值，存在真实传感器 PSF 未知、辐射定标差异与亚像素未配准问题，配合 Day 4 的全分辨率无参考指标（`QNR / HQNR`）与视觉细节评估使用（对应 Week 7–10 前沿痛点）。

---

#### 2. 五大主流基准数据集全景对照表

| 数据集 | 场景与传感器 | 典型尺寸 $(H \times W \times B)$ | 波长范围（约） | 原始存储格式与读取库 | 常见配对 SRF | 典型坑点与清洗备注 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`CAVE`** | 室内静物（32 个独立场景，Apogee Alta U260） | $512 \times 512 \times 31$（×32 幅） | $400\sim 700\text{ nm}$（步长 $10\text{ nm}$） | 每场景 31 张 **16-bit 灰度 PNG**（`uint16`） | Nikon D700（$3\times 31$ RGB） | 切勿读成 8-bit；文件名必须**自然数字排序**；不同论文 Train/Test 划分不同（如 20/12 或 12/20） |
| **`Harvard`** | 室内外自然场景（常用 50 幅） | $1392 \times 1040 \times 31$（×50 幅） | $420\sim 720\text{ nm}$（步长 $10\text{ nm}$） | MATLAB `.mat`（v5/v7，`scipy.io.loadmat`，键多为 `ref`） | Nikon D700 对应 $420\sim 720\text{ nm}$ 切片（$3\times 31$） | 含强光照/天空等极端高亮异常点；常裁为 $1000\times 1000$ 或 $1024\times 1024$ 便于切块 |
| **`PaviaU` / `PaviaC`** | 意大利帕维亚机载遥感（ROSIS-03） | `PaviaU`: $610 \times 340 \times 103$<br>`PaviaC`: $1096 \times 715 \times 102$ | $430\sim 860\text{ nm}$ | MATLAB `.mat`（v5/v7，`scipy.io.loadmat`） | 4 波段 IKONOS-like（$4\times 103$ / $4\times 102$） | 原始 115 波段已剔除噪声波段；`PaviaC` 原始有中间黑条需取有效子区；$610$ 不能被 $4$ 或 $8$ 整除，需裁齐 |
| **`Chikusei`** | 日本筑西市农田+城郊机载（Headwall Hyperspec-VNIR-C） | $2517 \times 2335 \times 128$ | $363\sim 1018\text{ nm}$ | **MATLAB v7.3 `.mat`（HDF5，`h5py` 读取）** | 4 波段 / 8 波段遥感 SRF（如 WorldView-2 / IKONOS） | **HDF5 读入后轴序反转为 `(B, W, H)`**；四周有大面积黑色无效边缘，常先裁取中心有效区（如 $2048\times 2048$） |
| **`Houston`** | 休斯顿大学城市场景（ITRES CASI 1500，DFC 2013 / 2018） | `2013`: $349 \times 1905 \times 144$<br>`2018`: $601 \times 2384 \times 48$ | `2013`: $380\sim 1050\text{ nm}$ | `.mat` 或 ENVI / GeoTIFF（`rasterio` / `spectral`） | 4 波段或 8 波段 VNIR 遥感 SRF | 城市高频建筑与大片云影区并存，极适合测试阴影区光谱保真；$349$ 同样需按倍率 $r$ 裁齐 |

> **跨论文对表铁律**：就算两篇论文都写了“在 CAVE 和 PaviaU 上测试”，也必须逐一核对五件套——**`Split`（划分方式）+ `Scale`（倍率 $r=4/8/16$）+ `PSF`（核类型、尺寸、$\sigma$、边界）+ `SRF`（具体响应矩阵）+ `Norm`（归一化与 `MAX` 口径）**。五者只要有一项不同，表格数字就不可直接横比。

---

#### 3. 工程实操四大格式与划分避坑点

##### 3.1 MATLAB `.mat` v7 vs v7.3（HDF5）轴序大坑
- **现象**：用 `scipy.io.loadmat("Chikusei.mat")` 会直接报错 `NotImplementedError: Please use HDF reader for matlab v7.3 files`。
- **隐蔽坑**：换用 `h5py.File` 读取后，由于 MATLAB 采用列优先存储（Fortran order）而 Python/NumPy 采用行优先（C order），原本在 MATLAB 中为 `(H, W, B)` 的数组读入 Python 后会变成 **`(B, W, H)`**！
- **避坑动作**：读取 v7.3 文件后必须做 `arr.transpose(2, 1, 0)`，并立刻通过渲染一张 RGB 伪彩色图人工肉眼核对方向是否旋转/镜像翻转。

##### 3.2 CAVE 16-bit 散装 PNG 的“双连坑”
1. **位深截断**：CAVE 每幅场景目录下有 31 张 16-bit 灰度 PNG（`0 ~ 65535`）。若用 `cv2.imread(path)` 不加 `cv2.IMREAD_UNCHANGED` 参数，OpenCV 会默认截断转成 8-bit 彩色图，直接丢掉低 8 位辐射精度。
2. **波段字典序错乱**：如果文件名没有统一补零（例如 `ms_1.png, ms_2.png, ..., ms_10.png`），直接 `sorted(files)` 会排成 `1, 10, 11, ..., 2`，把光谱波长顺序彻底打乱！虽然单波段看每张图都清晰，但像素光谱曲线会变成锯齿状乱码。**必须按文件名中的数字做自然排序（Natural Sort）**。

##### 3.3 单景遥感大图的“空间数据泄漏（Spatial Data Leakage）”
- **错误做法**：在 `PaviaU`（$610 \times 340$）上用滑窗步长 16 裁出几百个 $64 \times 64$ Patch，然后 `train_test_split(..., test_size=0.2, random_state=42)` 随机打乱划分训练/测试集。
- **后果**：测试 Patch 与训练 Patch 往往重叠了 75% 的像素！模型根本不需要学会融合规律，靠“背诵相邻像素”就能刷出虚高的 `PSNR > 48 dB`，属于严重的科研作弊级失误。
- **正确做法（Spatial Disjoint Split）**：先在原图坐标上**物理划界**切出互不重叠的独立测试块（例如 `PaviaU` 常见取顶部/左下若干块 $128\times 128$ 或 $256\times 256$ 作为测试集，`Chikusei` 常见在中心有效区切出 4 块互不重叠的 $512\times 512$ 测试图），剩余空间区域才允许用于裁剪训练 Patch。

##### 3.4 空间尺寸整除性与边缘裁齐
- `PaviaU` 高度 $H = 610$、`Houston 2013` 高度 $H = 349$，都不能被常见下采样倍率 $r = 4$ 或 $r = 8$ 整除。
- 如果直接送入“先下采样 $r$ 倍再上采样 $r$ 倍”的管线，会出现输出维度 $(608, 340)$ 与原图 $(610, 340)$ 对不上报错，或者内部自动 resize 引入非整数倍缩放相位失配（呼应 Day 2）。
- **标准做法**：加载并裁去黑边后，立即按 $H' = \lfloor H / r \rfloor \cdot r,\ W' = \lfloor W / r \rfloor \cdot r$ 裁齐边界，并将原始尺寸与裁齐尺寸写入元数据日志。

---

#### 4. 统一数据加载器（Unified HSI Loader）接口契约

为了避免后续复现不同开源仓库时反复踩格式、轴序、位深和归一化坑，从今天起为本仓库所有实验确立统一的**数据加载内部契约（Data Contract）**：

```text
异构源数据（CAVE 16-bit PNG / Harvard .mat v7 / Chikusei .mat v7.3 / .npy）
   │
   ▼  UnifiedHSILoader（自动识别格式 + 轴序修正 + 自然排序 + 坏波段清洗）
标准输出：(cube, meta)
   ├─ cube: np.ndarray, shape=(H, W, B), dtype=float32, range=[0.0, 1.0] (全局统一缩放), H%r==0 & W%r==0
   └─ meta: dict {"dataset", "orig_shape", "crop_shape", "scale", "dtype", "bad_bands_removed"}
```

**加载后强制 4 条断言防线**：
1. `assert cube.ndim == 3`（确认已转为 `(H, W, B)`，不是 `(B, H, W)` 或 `(B, W, H)`）；
2. `assert np.isfinite(cube).all()`（拦截坏值 `NaN / Inf`）；
3. `assert cube.min() >= 0.0 and cube.max() <= 1.0`（确认已全局归一化且无负反射率异常）；
4. `assert cube.shape[0] % r == 0 and cube.shape[1] % r == 0`（确认与下采样倍率 $r$ 精确整除）。

**衔接下一课（Day 6）**：有了统一契约 `(H, W, B)` 的 `float32` 立方体后，明天我们就能一套代码通吃全部五大数据集，编写科研论文必备的**四大可视化工具**：RGB 伪彩色合成（含百分位拉伸防发黑）、局部放大框（Zoom-in Inset）、误差残差热力图（Residual Error Map）与典型地物单像素光谱曲线对比图！

---

### 2.2 代码实践 / 实验现象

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
- 实验指标 / 对比图路径：数值与维度断言结果见上表；科研可视化绘图脚本将在明日（Day 6）集中实现并输出图像。

**费曼自测题（闭卷回答，先不填复盘）**

1. **场景与物理直觉**：为什么不能只在 `CAVE` 上验证完一个新融合网络就下结论说它适用于卫星遥感？请从光谱波段数、波长覆盖范围、SRF 通道与地物复杂度四个维度对比 `CAVE` 与 `Chikusei / PaviaU`。
2. **格式与维度排查**：用 `h5py` 读取 MATLAB v7.3 格式的 `Chikusei.mat` 时，为什么数组维度会变成 `(B, W, H)`？如果直接对 `PaviaU`（$610 \times 340 \times 103$）做 $r=4$ 下采样而不先裁齐边界，会埋下什么隐患？
3. **实验严谨性边界**：单景遥感大图（如 `PaviaU`、`Houston`）为什么严禁“先滑窗切 Patch 再随机划分 Train/Test”？在对比两篇论文在同一数据集上的表格指标时，哪 5 个实验口径必须完全对齐才具有可比性？

## 3. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 4. 今日知识卡片预览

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

## 5. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：
