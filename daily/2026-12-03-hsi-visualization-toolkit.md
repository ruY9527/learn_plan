---
date: 2026-12-03
week: Week 1
track: hsi-msi
secondaryTracks: []
type: study
topic: Day 6 - 科研级高光谱可视化：RGB 伪彩色合成、局部放大、残差热力图与光谱曲线
summary: 梳理顶会论文四大高光谱可视化规范，破解伪彩色独立拉伸与残差图不共享 vmax 两大坑，并沉淀可复用绘图脚本。
tags: [HSI-MSI, 可视化, 残差热力图, 伪彩色, 光谱曲线]
status: generated
hasCards: true
---

# 2026-12-03｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **四合一视觉证据链互补**：当两个模型 `PSNR` 同在 `42~44 dB` 时，整图肉眼难辨差异，必须联合展示 **RGB 伪彩色 + 高频 Zoom-in + 残差热力图 + 单像素光谱曲线**——残差图抓空间边缘模糊，光谱曲线抓微弱波峰漂移。
> 2. **伪彩色“共享 GT 百分位拉伸”铁律**：2%–98% 拉伸上下界 $(L_c^{\mathrm{GT}}, U_c^{\mathrm{GT}})$ **只能在真值 GT 上算一次**，再统一套给所有对比方法；各方法独立拉伸相当于自动“美颜”，会把 `1.05×` 整体辐射偏移完全抹平。
> 3. **残差热力图“共享 `vmin=0` 与 `shared_vmax`”红线**：不共享 `vmax` 会让最大误差更大的差方法在视觉上反而更暗更干净！工程上取所有方法合并残差的 **99.5% 分位数**作为统一 `shared_vmax`，配感知均匀色图（`inferno / viridis`）与唯一共享 Colorbar。

**位置与权威来源**：Week 1 Day 6（基础底座收官实操），承接 [Day 5 统一数据契约](./2026-12-02-hsi-benchmark-datasets.md)，并将可复用绘图工具沉淀至 [hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py)。权威规范：Yokoya et al. (*IEEE GRSM* 2017)、Dian et al. (*Information Fusion* 2021) 论文排版范式，以及 Matplotlib 官方感知均匀色图指南（*Choosing Colormaps in Matplotlib*）。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Spectral Python (SPy) 官方指南](https://www.spectralpython.net/user_guide.html) | SPy Docs | 高光谱立方体读取、伪彩色波段映射与 2% 线性拉伸标准做法 |
| 必读 | [Spectral Python GitHub 源码仓库](https://github.com/spectralpython/spectral) | GitHub | 查看 imshow / view_cube 等交互可视化的底层实现 |
| 选读 | [scikit-image SSIM 视觉对比示例](https://scikit-image.org/docs/stable/auto_examples/transform/plot_ssim.html) | scikit-image Docs | 参考结构相似性与误差热力图的科研配色与排版 |
| 选读 | [MST++ 可视化与评测脚本](https://github.com/caiyuanhao1998/MST-plus-plus) | Cai et al. / GitHub | 学习顶会代码如何批量输出 RGB 伪彩色与局部放大对比图 |
| 选读 | [Hyperspectral-Imaging 资源索引](https://github.com/xianchaoxiu/Hyperspectral-Imaging) | GitHub 社区 | 查阅多篇高光谱顶会论文的对比图与光谱曲线呈现范式 |

</details>

---

#### 1. 顶会论文“四合一”可视化范式深度拆解

**Why｜全局平均指标会掩盖局部致命伪影。** 一张 $512\times 512$ 图像的全局 `mPSNR` 会把“建筑边缘严重振铃”或“某一窄波段峰位漂移”稀释到小数点后两位。点击下方标签页，逐一掌握四大互补视图的设计标准与避坑判据：

<div class="il-tabs" data-title="顶会 HSI-MSI 论文四大可视化视图规范">
<section data-tab="1. RGB 伪彩色合成">

**作用**：建立场景整体视觉直觉，快速发现全局色偏、对比度坍塌与大面积伪影。

**核心公式（共享 GT 2%–98% 百分位拉伸）**：
真实遥感反射率呈长尾分布（少数金属屋顶反光极高，95% 地物挤在低值区），直接 `[0, max]` 线性映射会整图发黑。对选定三通道 $(c_R, c_G, c_B)$，只在 **GT** 上统计第 2% 与第 98% 分位数 $L_c^{\mathrm{GT}}, U_c^{\mathrm{GT}}$，再对 GT 与全部方法统一施加：

$$
I_c^{\mathrm{vis}}[u, v] = \operatorname{clip}\!\left(\frac{I_c[u, v] - L_c^{\mathrm{GT}}}{U_c^{\mathrm{GT}} - L_c^{\mathrm{GT}}},\; 0,\; 1\right), \qquad c \in \{R, G, B\}
$$

**红线**：严禁对每个方法各自算 2%–98% 分位数，且必须在图注中写明所选波段序号（0-based 或 1-based）。

</section>
<section data-tab="2. 局部放大框 (Zoom-in)">

**作用**：把高频边缘锐利度、锯齿振铃与细小地物纹理放大 $2\times \sim 4\times$，让审稿人一眼分辨空间重建质量。

**构图黄金原则**：
- **选区判据**：专挑高频建筑边缘、道路与植被交界处、规则条纹纹理，**切忌框选大片纯色天空或操场**；
- **对齐规范**：所有对比方法的放大框必须使用完全相同的像素坐标 `(y0:y1, x0:x1)`，原图框线与放大子图边框同色（如 `#EF4444` 亮红或 `#FACC15` 亮黄），放大框隐藏坐标轴刻度。

</section>
<section data-tab="3. 误差残差热力图">

**作用**：将肉眼无法察觉的微小像素偏差映射为高对比度热力图，精准定位误差集中在边缘、阴影还是平坦区。

**三维误差立方体 $\mathcal{E} = \mathcal{Z} - \widehat{\mathcal{Z}}$ 的两种核心聚合**：

$$
M_{\mathrm{MAE}}[u,v] = \frac{1}{B}\sum_{k=1}^{B} \bigl|\mathcal{Z}_k[u,v] - \widehat{\mathcal{Z}}_k[u,v]\bigr|, \qquad
M_{\mathrm{RMSE}}[u,v] = \sqrt{\frac{1}{B}\sum_{k=1}^{B} \bigl(\mathcal{Z}_k[u,v] - \widehat{\mathcal{Z}}_k[u,v]\bigr)^2}
$$

（若专查光谱形状失真，还可画逐像素光谱角图 $M_{\mathrm{SAM}}[u,v]$。）

**四条铁律**：① 跨方法强制共享 `vmin = 0` 与 `vmax = shared_vmax`（常取合并残差 **99.5% 分位**）；② 用感知均匀色图 `inferno / magma / viridis` 替代会制造假边界的彩虹色 `jet`；③ 零误差归暗且放唯一共享 Colorbar；④ 若做 `5×/10×` 增益放大必须明示。

</section>
<section data-tab="4. 单像素光谱曲线">

**作用**：将典型地物像素的 $B$ 个波段展开为二维折线，专抓“空间很锐利但局部波峰偏移”的隐蔽光谱失真。

**绘图规范**：
- 选 **2~3 类典型地物**（植被红边、建筑屋顶、阴影/水体），标注像素坐标 `(y, x)`；
- **横轴优先标物理波长（nm）**而非裸索引 `0..102`；
- GT 用深色实线，各对比方法用高区分度的虚线/点划线，必要时在图例附该像素局部 `SAM` 值。

</section>
</div>

---

#### 2. 常见基准数据集伪彩色波段速查表

| 数据集 | 总波段 $B$ | 典型伪彩色用途 | 参考近似波段位置（0-based R / G / B） | 说明 |
| :--- | :---: | :--- | :--- | :--- |
| **`CAVE`**（$400\sim 700\text{ nm}$） | 31 | 真彩色（Natural RGB） | 约 `650 / 550 / 450 nm` → `(25, 15, 5)` | 步长 $10\text{ nm}$，最直观自然 |
| **`Harvard`**（$420\sim 720\text{ nm}$） | 31 | 真彩色（Natural RGB） | 约 `650 / 550 / 450 nm` → `(23, 13, 3)` | 起始波长为 $420\text{ nm}$ 而非 $400\text{ nm}$，勿套用 CAVE 索引 |
| **`PaviaU`**（$430\sim 860\text{ nm}$） | 103 | 标准假彩色 / 近真彩色 | 假彩色 `NIR/R/G` 约 `(80, 50, 20)`；真彩色约 `(53, 31, 8)` | 假彩色让植被呈鲜红色，边界对比度显著强于真彩色 |
| **`Chikusei`**（$363\sim 1018\text{ nm}$） | 128 | 真彩色 / 标准假彩色 | 真彩色约 `(61, 36, 10)` | 图注必须注明具体波段号 |
| **`Houston 2013`**（$380\sim 1050\text{ nm}$） | 144 | 真彩色 / 标准假彩色 | 真彩色约 `(59, 40, 23)` | 城市大片云影区在百分位拉伸下细节立现 |

---

#### 3. 具体数值手算例：为什么“独立拉伸”与“独立色阶”会彻底颠倒结论？

<details class="il-fold">
<summary>展开手算实例：用具体数字算透 2%–98% 独立拉伸抹平色偏 & 独立 vmax 颠倒黑白</summary>

**实例 A｜伪彩色独立拉伸如何“美颜”掉 1.05× 全局辐射偏移**
设 GT 红通道的 2%–98% 分位界为 $L^{\mathrm{GT}} = 0.16,\ U^{\mathrm{GT}} = 0.78$（动态范围 $0.62$）。某地物像素真值 $I^{\mathrm{GT}} = 0.47$，则 GT 显示亮度为：
$$
I_{\mathrm{vis}}^{\mathrm{GT}} = \frac{0.47 - 0.16}{0.78 - 0.16} = \frac{0.31}{0.62} = 0.500
$$
现在假设 Method A 存在严重的 **+5% 整体辐射偏亮**（$\widehat{I} = 1.05 I^{\mathrm{GT}}$，该像素值为 $0.4935$）：
1. **正确做法（共享 GT 拉伸界）**：$\widehat{I}_{\mathrm{vis}} = \frac{0.4935 - 0.16}{0.62} = \mathbf{0.538}$，明显偏亮，色偏立刻暴露！
2. **错误做法（Method A 独立拉伸）**：其自身分位界同步放大为 $1.05 L^{\mathrm{GT}}$ 与 $1.05 U^{\mathrm{GT}}$，代入公式：
   $$
   \widehat{I}_{\mathrm{vis}}^{\text{indep}} = \frac{1.05 \times 0.47 - 1.05 \times 0.16}{1.05 \times 0.78 - 1.05 \times 0.16} = \frac{1.05(0.47 - 0.16)}{1.05(0.78 - 0.16)} = \mathbf{0.500}
   $$
   分子分母的 $1.05$ **精确约掉**！Method A 看起来和 GT 一模一样，严重辐射失真被彻底藏住！

**实例 B｜残差图不共享 `vmax` 如何让差方法显得比好方法更“干净”**
取今日 1.2 节真实实验数据：Method A（过平滑）最大 MAE 误差为 `0.1190`，Method B（锐利）最大 MAE 误差为 `0.0187`。考察同一个绝对误差为 **`0.0150`** 的像素：
1. **错误做法（各自默认 `imshow(err)`）**：
   - Method A 映射亮度：$0.0150 / 0.1190 = \mathbf{12.6\%}$（`inferno` 中呈极暗紫黑色）；
   - Method B 映射亮度：$0.0150 / 0.0187 = \mathbf{80.2\%}$（`inferno` 中呈刺眼亮橙黄色）！
   - **荒谬结果**：同样的 `0.0150` 误差，在差方法里几乎看不见，在好方法里却亮得刺眼！
2. **正确做法（共享合并 99.5% 分位 `shared_vmax = 0.0916`）**：
   - 两者的 `0.0150` 误差均统一映射为 $0.0150 / 0.0916 = \mathbf{16.4\%}$，视觉亮度严格正比于真实物理误差，完全公平可比。

</details>

##### 交互式参数沙盒：拖动拉伸界、辐射偏移与 `shared_vmax` 观察视觉失真

```il-sim
{
  "title": "共享拉伸界与共享残差 vmax 交互诊断沙盒",
  "subtitle": "调节 GT 拉伸界 L/U、方法辐射缩放偏差与残差色阶上限 vmax，对比共享 vs 独立映射的视觉保真度",
  "params": [
    { "id": "L", "label": "GT 2% 下界 L", "min": 0.02, "max": 0.35, "step": 0.01, "value": 0.16 },
    { "id": "U", "label": "GT 98% 上界 U", "min": 0.50, "max": 0.98, "step": 0.01, "value": 0.78 },
    { "id": "gain", "label": "方法辐射缩放倍率", "min": 0.80, "max": 1.25, "step": 0.01, "value": 1.08 },
    { "id": "vmax", "label": "残差共享上限 shared_vmax", "min": 0.02, "max": 0.15, "step": 0.005, "value": 0.09 }
  ],
  "metrics": [
    { "label": "GT 像素 0.47 显示亮度", "expr": "clamp((0.47 - L) / max(U - L, 0.01), 0, 1)", "precision": 3 },
    { "label": "共享拉伸下方法亮度", "expr": "clamp((0.47 * gain - L) / max(U - L, 0.01), 0, 1)", "precision": 3, "highlight": true },
    { "label": "独立拉伸下方法亮度(伪装)", "expr": "clamp((0.47 - L) / max(U - L, 0.01), 0, 1)", "precision": 3 },
    { "label": "误差 0.015 在共享热力图占比", "expr": "clamp(0.015 / vmax, 0, 1) * 100", "unit": "%", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "像素绝对误差 MAE",
    "yLabel": "热力图归一化亮度 (0~1)",
    "xMin": 0,
    "xMax": 0.12,
    "steps": 24,
    "yMin": 0,
    "yMax": 1.05,
    "series": [
      { "label": "共享色阶 x / shared_vmax", "expr": "clamp(x / vmax, 0, 1)", "color": "#6366f1" },
      { "label": "Method B 独立色阶 x / 0.0187", "expr": "clamp(x / 0.0187, 0, 1)", "color": "#ef4444" }
    ]
  },
  "insights": [
    { "when": "abs(gain - 1.0) >= 0.04", "text": "当前存在明显辐射偏移：共享拉伸立刻暴露了亮度偏差，而独立拉伸通过分子分母约去 gain 彻底藏住了误差！" },
    { "when": "vmax < 0.04", "text": "shared_vmax 设得过小：误差大于 vmax 的区域全部饱和截断为纯白/纯黄，丢失高误差区的细节梯度。" },
    { "when": "vmax >= 0.12", "text": "shared_vmax 过大（如直接取单点极端最大值）：正常误差区被压暗到底部，整张图发黑难以看清空间分布。" },
    { "when": "vmax >= 0.04", "text": "合理共享色阶区：所有方法处于同一线性标尺下，99.5% 分位既能过滤极端离群噪点，又能保持清晰热力对比度。" }
  ]
}
```

---

#### 4. 可复现顶会论文出图流水线（分步推演）

<div class="il-stepper" data-title="hsi_vis.py 科研四合一对比图标准工作流">
<section data-step="1. 对齐输入契约">

- 从 Day 5 的 `UnifiedHSILoader` 接收 GT 与所有对比方法立方体，确保统一为 `(H, W, B)`、`float32`、`[0, 1]`；
- 核对真实波长数组 `wavelengths`（单位 `nm`），避免横轴只显示裸波段序号。

</section>
<section data-step="2. 锁定 GT 共享拉伸界">

- 调用 `compute_stretch_bounds(gt, rgb_bands, 2.0, 98.0)`，仅在 GT 上计算一次 `(lows, highs)`；
- 将同一组 `bounds` 传入 `make_false_color(cube, rgb_bands, bounds)` 生成 GT 与所有方法的伪彩色图。

</section>
<section data-step="3. 绑定高频 ROI 放大框">

- 在高频边缘区域选定统一坐标框 `(y0, y1, x0, x1)`，对每张伪彩色图裁剪相同区域并放大显示，绘制同色高亮矩形边框与引导线。

</section>
<section data-step="4. 合并统计 shared_vmax">

- 调用 `compute_residual_map(gt, pred, mode="mae")` 计算各方法二维误差图；
- 将所有方法残差展平拼接后取 **99.5% 分位**得到 `shared_vmax`，统一以 `vmin=0.0, vmax=shared_vmax, cmap="inferno"` 绘图并配唯一 Colorbar。

</section>
<section data-step="5. 绘制波长光谱曲线与高分导出">

- 选取典型地物像素 `(py, px)`，横轴用 `wavelengths (nm)` 叠加 GT 实线与各方法虚线；
- 导出 `300 DPI` PNG/PDF，并在图注写明：`波段索引 + 2%-98% 共享拉伸 + MAE 共享色阶范围 [0, shared_vmax]`。

</section>
</div>

---

### 1.2 代码实践 / 实验现象

**实验目的**：在仓库 [hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py) 中沉淀可长期复用的科研可视化工具模块，并用合成 31 波段场景（$400\sim 700\text{ nm}$）对比两个特征鲜明的融合候选——**Method A（空间 5×5 过平滑模糊）** vs **Method B（边缘锐利但带 4% 正弦光谱漂移）**，验证四合一对比图的互补诊断能力。

**核心接口逻辑摘录**（完整可运行脚本见 [hsi_msi_fusion/code/hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py)）：

```python
def compute_stretch_bounds(cube, bands, p_low=2.0, p_high=98.0):
    """基于 GT 计算 2%~98% 百分位拉伸上下界，供所有方法共享。"""
    rgb = cube[:, :, list(bands)].astype(np.float32)
    lows, highs = np.percentile(rgb, p_low, axis=(0, 1)), np.percentile(rgb, p_high, axis=(0, 1))
    return lows, np.maximum(highs, lows + 1e-6)

def make_false_color(cube, bands, bounds):
    """共享 GT 的 bounds 做线性拉伸，杜绝各方法独立美颜。"""
    rgb = cube[:, :, list(bands)].astype(np.float32)
    return np.clip((rgb - bounds[0][None, None, :]) / (bounds[1] - bounds[0])[None, None, :], 0.0, 1.0)

def compute_residual_map(ref, est, mode="mae"):
    diff = ref.astype(np.float32) - est.astype(np.float32)
    return np.sqrt(np.mean(diff ** 2, axis=-1)) if mode == "rmse" else np.mean(np.abs(diff), axis=-1)

# 跨方法共享色阶上限（取合并残差 99.5% 分位数，避免离群噪点压黑全图）
shared_vmax = float(np.percentile(np.concatenate([res_a.ravel(), res_b.ravel()]), 99.5))
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5、Matplotlib 3.10.6）：

| 诊断项 | 实测输出 | 视觉解读 |
| :--- | :--- | :--- |
| 共享 GT 2%–98% RGB 拉伸界 | `low=[0.1606, 0.1726, 0.2448]`，`high=[0.7752, 0.7065, 0.4206]` | 三幅伪彩色图严格处于同一亮度与对比度基准 |
| Method A（过平滑）MAE 残差 | `mean=0.0180`，`max=0.1190` | 残差热力图在圆盘边界与条纹处亮起明显的亮黄色高误差环 |
| Method B（锐利+轻微光谱漂移）MAE 残差 | `mean=0.0117`，`max=0.0187` | 共享 `vmax=0.0916` 下整体深暗，但左下角单像素光谱曲线精准暴露了它在 `635 nm` 波峰处的幅值下偏 |

- **实验指标 / 对比图路径**：已生成四合一科研可视化示范图 [2026-12-03_vis_demo.png](../hsi_msi_fusion/assets/2026-12-03_vis_demo.png)（完整源码见 [hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py)）。
- **实验边界**：本示范图采用 31 波段合成几何场景验证可视化工具箱的拉伸、ROI 放大、共享色阶与光谱曲线绘制逻辑，不代表具体真实融合模型性能；后续 Week 3 复现开源模型时可直接导入 `hsi_vis.py` 绘制真实数据集对比图。

---

#### 5. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 6 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "如果对方法 A 和方法 B 的 RGB 伪彩色图各自独立执行 2%–98% 百分位线性拉伸，会产生什么学术隐患？",
      "options": [
        "会导致图像分辨率下降一半",
        "会通过分子分母约去整体缩放因子，彻底抹平方法 A 的全局辐射偏亮/偏暗失真",
        "会导致 Matplotlib 报错无法保存 PDF"
      ],
      "answer": 1,
      "explain": "若预测值整体缩放为 α·GT，独立拉伸时其 2% 和 98% 分位也会同步缩放 α 倍，导致分子分母的 α 相互抵消，辐射偏差被完全“美颜”掩盖。"
    },
    {
      "q": "绘制跨方法误差残差热力图时，为什么常取合并残差的 99.5% 分位数而非绝对最大值作为 shared_vmax？",
      "options": [
        "因为 99.5% 分位数计算比 max() 更快",
        "防止极少数极端离群噪点把色阶上限拉得过高，导致 99% 的正常误差区域全被压黑看不清结构",
        "因为 inferno 色图不支持超过 1.0 的数值"
      ],
      "answer": 1,
      "explain": "单个异常边缘像素可能带来远高于平均水平的误差；取合并后的 99.5% 分位既能保持跨方法同一标尺，又能保留主体误差区的丰富对比度。"
    },
    {
      "q": "在今日示范实验里，Method B 的空间边缘很锐利、共享残差热力图也很暗，最终是哪张子图抓出了它在 635 nm 处的波峰幅值下偏？",
      "options": [
        "局部放大对比框（Zoom-in ROI）",
        "单像素物理波长光谱曲线（Spectral Signature）",
        "全局 MAE 平均值"
      ],
      "answer": 1,
      "explain": "残差热力图对所有波段做了空间平均，微弱的局部波峰漂移容易被稀释；单像素光谱曲线沿物理波长完整展开全部波段，一眼就能揪出 635 nm 处的局部失真。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **视觉与物理直觉**：在融合对比图里，为什么即使两个方法的 `PSNR` 只差 `0.6 dB`，我们仍然需要同时展示“局部放大框（Zoom-in）+ 误差残差热力图 + 单像素光谱曲线”？本节示范图中，Method B 在残差热力图上看起来很暗，是哪张子图抓出了它的光谱峰漂移？
2. **公式与色阶铁律**：写出 `2%–98%` 百分位线性拉伸公式与逐像素 `MAE` 残差热力图公式；解释为什么跨方法绘制残差图时必须强制共享 `vmin=0` 和 `shared_vmax`，以及为何常取合并残差的 `99.5%` 分位数而非绝对最大值作为 `shared_vmax`。
3. **学术规范避坑**：为什么科研伪彩色图严禁对每个对比方法各自独立做 Min-Max / 百分位拉伸？为什么现代顶会论文越来越推荐用 `inferno / viridis` 替代传统的 `jet` 色图？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：全局均值指标会稀释局部高频边缘振铃与窄波段光谱失真；Zoom-in 查空间锐度、残差热力图查误差空间分布、光谱曲线查逐波段物理保真。本节示范图中，正是**单像素光谱曲线**揪出了 Method B 在 `635 nm` 波峰处的幅值下偏。
2. **第 2 题要点**：线性拉伸为 $\operatorname{clip}((I_c - L_c^{\mathrm{GT}})/(U_c^{\mathrm{GT}} - L_c^{\mathrm{GT}}), 0, 1)$，MAE 残差为 $\frac{1}{B}\sum_k |Z_k - \widehat{Z}_k|$。不共享 `vmax` 会让最大误差更大的差方法在相对色阶下显得更暗更干净；取合并 99.5% 分位可避免单个极端离群点把主体区域压黑。
3. **第 3 题要点**：独立拉伸会约掉全局辐射缩放与偏置，藏住色偏与亮度失真；传统 `jet` 色图在青/黄区亮度剧烈跳变，会人为制造不存在的“假边缘”且对色弱读者极不友好，而 `inferno / viridis` 亮度单调递增、感知均匀。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览

共 6 张，均为 1080 × 1440 像素（3:4），以学术白、靛蓝与青蓝为统一视觉主题。

![01 四种视图，一套配色](../assets/cards/2026-12/2026-12-03_01_cover.png)

*01｜伪彩、放大、残差、光谱曲线四张图分工明确，缺一张就得靠正文补。*

![02 基准必须在真值上算一次](../assets/cards/2026-12/2026-12-03_02_formula.png)

*02｜拉伸区间只在真值上统计一次，再套给所有方法，图才具有可比性。*

![03 独立拉伸会藏住光谱漂移](../assets/cards/2026-12/2026-12-03_03_comparison.png)

*03｜独立拉伸让两张图都鲜艳，共享窗口下 635 nm 的偏紫立刻暴露。*

![04 误差图只画一个量与一个色标](../assets/cards/2026-12/2026-12-03_04_code.png)

*04｜共享 vmin 与 vmax、感知均匀色标、零误差落最暗端，三条缺一不可。*

![05 波段选错，整张图白画](../assets/cards/2026-12/2026-12-03_05_concept.png)

*05｜伪彩索引要写进图注，同一数据集换三组索引结论可能完全相反。*

![06 评审只看四件事](../assets/cards/2026-12/2026-12-03_06_summary.png)

*06｜拉伸、色标、色带、增益倍数，四项自查做完图才不会拉低结论。*

> 卡片口径说明：拉伸上下界由本日脚本在真值三通道上按 2% 与 98% 分位统计，实测下界 0.1606 / 0.1726 / 0.2448，上界 0.7752 / 0.7065 / 0.4206；残差图的共享上界取所有方法合并后的 99.5 分位，为 0.0916。伪彩索引均为 1-based 波段号，与各数据集常见的 MATLAB 索引习惯一致。

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：
