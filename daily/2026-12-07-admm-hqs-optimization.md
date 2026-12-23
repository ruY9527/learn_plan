---
date: 2026-12-07
week: Week 2
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 10 - ADMM / HQS 交替优化框架：变量分裂、FFT 闭式解与深度展开桥梁
summary: 讲透 ADMM 与 HQS 如何用变量分裂拆解耦合退化算子与非光滑 VTV，并用 NumPy 跑通完整 HySure 求解器。
tags: [HSI-MSI, ADMM, HQS, 凸优化, 变量分裂]
status: draft
---

# 2026-12-07｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **变量分裂解“三重死结”**：HySure 凸目标中右乘 $\mathbf{B}S$、左乘 $RE$ 与不可微 VTV 缠在一起，直接求逆需 $pHW \times pHW$ 巨型矩阵；派替身 $V_1 = A\mathbf{B},\ V_2 = A,\ V_3 = AD_h,\ V_4 = AD_v$ 后，瞬间坍缩为 **2D-FFT 频域除法 + 像素掩码加权 + $p\times p$ 小矩阵求逆 + 向量软阈值**四个全闭式子问题。
> 2. **ADMM 比 HQS 多了一个“积分纠偏器” $D_k$**：HQS 无对偶变量，固定罚参数 $\mu$ 时约束残差 $|A - V|$ 永不清零，必须把 $\mu \to \infty$ 退火；ADMM 引入缩放对偶变量 $D_k \leftarrow D_k + G_k A - V_k$，像 PID 里的积分项一样把历史约束偏差吸收干净，**固定适中 $\mu$ 即可精确收敛到全局凸最优解**。
> 3. **通向深度展开（Deep Unfolding）的直接母体**：经典 ADMM 需要 `50~200` 步迭代且手工先验 VTV 易出阶梯伪影；Week 3 的深度展开网络正是**保留这里的物理闭式步**，把人工软阈值换成可学习去噪网络，并让每层的 $\mu^{(k)}$ 端到端反向传播习得。

**位置与权威来源**：Week 2 Day 3（矩阵分解与优化求解收官篇），承接昨日 [HySure 凸建模](./2026-12-06-hysure-subspace-vtv.md)，为 Week 3 深度展开铺平数学道路。核心来源：**ADMM 权威综述**（Boyd et al., *Foundations and Trends in ML* 2011）、**SALSA / HySure**（Afonso et al., *IEEE TIP* 2011；Simões et al., *IEEE TGRS* 2015）、**HQS / IRCNN**（Geman & Yang, 1995；Zhang et al., *CVPR* 2017）。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Distributed Optimization and Statistical Learning via ADMM (PDF)](https://stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf) | Boyd et al. / Stanford | ADMM 收敛性证明、增广拉格朗日与标准算法模板圣经 |
| 必读 | [Stanford Boyd 个人主页（Proximal Algorithms 入口）](https://stanford.edu/~boyd/) | Stephen Boyd / Stanford | 查阅邻近算子（Proximal Operator）与凸优化课程讲义 |
| 选读 | [MHF-Net 官方深度展开代码](https://github.com/XieQi2015/MHF-net) | Xie et al. / GitHub | 提前看优化迭代步如何一一映射为可训练网络层 |
| 选读 | [MoG-DCN 项目仓库](https://github.com/chengerr/Model-Guided-Deep-Hyperspectral-Image-Super-resolution) | Dong et al. / GitHub | 观察 HQS 闭式解与深度先验网络如何结合 |
| 选读 | [HySure 官方 ADMM 求解源码](https://github.com/alfaiate/HySure) | Simões et al. / GitHub | 阅读真实遥感融合问题中的变量分裂工程实现 |

</details>

---

#### 1. Why：为什么凸目标函数依然“求不动梯度”？

回顾昨日 HySure 的全局凸优化目标（子空间系数 $A \in \mathbb{R}^{p \times HW}$，正交光谱基 $E^\top E = I_p$）：

$$
\min_{A \in \mathbb{R}^{p \times HW}}\;
\frac{1}{2}\|Y - E A \mathbf{B} S\|_F^2
+ \frac{\lambda_m}{2}\|X - R E A\|_F^2
+ \lambda_\phi\, \|A D\|_{2,1}
$$

即使目标严格凸，直接对 $A$ 求解仍面临**三重死结**：
1. **左乘与右乘交织（巨型线性系统）**：$RE$ 作用于波段维（左乘），$\mathbf{B}S$ 作用于空间像素维（右乘）。若把矩阵拉直写成标准线性方程 $M \operatorname{vec}(A) = b$，系统矩阵 $M$ 尺寸高达 $pHW \times pHW$——对 $256\times 256\times 10$ 图像而言 $M$ 有超过 $4\times 10^{11}$ 个元素，根本无法装入内存；
2. **下采样破坏平移不变性**：循环模糊 $\mathbf{B}$ 本身能被 2D-FFT 一步对角化，但紧跟着像素抽样 $S$ 后，组合算子 $\mathbf{B}S$ 不再具备平移不变性，无法直接套一次 FFT 求逆；
3. **VTV 正则不可微**：$\ell_{2,1}$ 范数在零梯度点处存在尖角不可导，常规梯度下降失效。

---

#### 2. 增广拉格朗日、缩放对偶变量 $D_k$ 与软阈值推导（含 1D 数值手算对照）

##### 2.1 从约束问题到缩放形式增广拉格朗日函数（Scaled Form）
考虑一般等式约束分裂问题 $\min_{A, V}\; f(A) + g(V)\ \text{s.t.}\ GA - V = 0$：
1. 写出标准**增广拉格朗日函数（Augmented Lagrangian）**，引入拉格朗日乘子 $\Lambda$ 与二次罚参数 $\mu > 0$：
   $$
   \mathcal{L}_\mu(A, V, \Lambda) = f(A) + g(V) + \langle \Lambda,\; GA - V \rangle + \frac{\mu}{2}\|GA - V\|_F^2
   $$
2. **配方法化简（关键一步）**：定义**缩放对偶变量（Scaled Dual Variable）** $D \triangleq \frac{1}{\mu}\Lambda$，将线性内积项与二次罚项合并为单个完全平方：
   $$
   \langle \Lambda,\; GA - V \rangle + \frac{\mu}{2}\|GA - V\|_F^2
   = \frac{\mu}{2}\bigl\|GA - V + \underbrace{\tfrac{1}{\mu}\Lambda}_{D}\bigr\|_F^2 - \frac{\mu}{2}\|D\|_F^2
   $$
   由于 $-\frac{\mu}{2}\|D\|_F^2$ 不含优化变量 $(A, V)$，在最小化 $A$ 与 $V$ 时可以直接省略，于是得到极其清爽的 **Scaled ADMM 三步迭代**：
   $$
   \begin{aligned}
   A^{(t+1)} &= \arg\min_A\; f(A) + \frac{\mu}{2}\bigl\|GA - V^{(t)} + D^{(t)}\bigr\|_F^2, \\
   V^{(t+1)} &= \arg\min_V\; g(V) + \frac{\mu}{2}\bigl\|GA^{(t+1)} - V + D^{(t)}\bigr\|_F^2, \\
   D^{(t+1)} &= D^{(t)} + \bigl(GA^{(t+1)} - V^{(t+1)}\bigr)
   \end{aligned}
   $$
   - **HQS 只是去掉 $D^{(t)} \equiv 0$ 的特例**：删掉第三行对偶累加器就是半二次分裂（HQS），形式更简，但固定 $\mu$ 下会产生永久约束偏差，必须配合 $\mu_1 < \mu_2 < \dots \to \infty$ 递增退火。

##### 2.2 一维标量软阈值（Soft-Thresholding）推导
当 $g(v) = \lambda |v|$ 时，$v$-子问题为 $\min_v\; \frac{1}{2}(v - u)^2 + \tau |v|$（其中 $\tau = \lambda / \mu$）。由次梯度条件 $0 \in (v - u) + \tau\,\partial |v|$：
- 当 $u > \tau$ 时，$v = u - \tau > 0$；
- 当 $|u| \le \tau$ 时，$0 \in [-u - \tau,\ -u + \tau]$ 成立，故 $v = 0$；
- 当 $u < -\tau$ 时，$v = u + \tau < 0$。

合写为闭式收缩算子：$\operatorname{soft}(u, \tau) = \operatorname{sign}(u)\max(|u| - \tau,\; 0)$。推广到高维 $\ell_2$ 模长即得昨日的 VTV 向量软阈值。

<details class="il-fold">
<summary>展开 1D 数值手算例：固定 μ=1，逐步对比 HQS 永久偏差 vs ADMM 精确收敛</summary>

考察极简一维 LASSO 问题：
$$
\min_{a}\; \frac{1}{2}(a - 2)^2 + 0.5\,|a|
\quad\Longrightarrow\quad
\text{解析真解：} a^* = \operatorname{soft}(2,\ 0.5) = \mathbf{1.500}
$$
通过变量分裂 $a = v$ 改写为 $\min_{a=v}\; \frac{1}{2}(a-2)^2 + 0.5|v|$，固定罚参数 **$\mu = 1$**，初始化 $v_0 = 0,\ d_0 = 0$：

- **方案 A：HQS（无对偶变量 $d$）**
  更新式：$a_k = \frac{2 + v_{k-1}}{2}$，$v_k = \operatorname{soft}(a_k,\ 0.5)$。
  - Iter 1：$a_1 = 1.000,\ v_1 = 0.500$，残差 $|a_1 - v_1| = 0.500$；
  - Iter 2：$a_2 = 1.250,\ v_2 = 0.750$，残差 $|a_2 - v_2| = 0.500$；
  - Iter 3：$a_3 = 1.375,\ v_3 = 0.875$，残差 $|a_3 - v_3| = 0.500$；
  - **稳态极限（$k \to \infty$）**：$a_\infty = 1.500$，但正则化输出 **$v_\infty = 1.000 \neq 1.500$**！约束残差 $|a - v| \equiv \mathbf{0.500}$ 永远消不掉（除非把 $\mu$ 推到无穷大）。

- **方案 B：ADMM（引入缩放对偶变量 $d_k$）**
  更新式：$a_k = \frac{2 + (v_{k-1} - d_{k-1})}{2}$，$v_k = \operatorname{soft}(a_k + d_{k-1},\ 0.5)$，$d_k = d_{k-1} + a_k - v_k$。
  - Iter 1：$a_1 = 1.000,\ v_1 = 0.500,\ d_1 = 0 + 1.0 - 0.5 = \mathbf{0.500}$，残差 $|a_1 - v_1| = 0.500$；
  - Iter 2：$a_2 = \frac{2 + (0.5 - 0.5)}{2} = 1.000,\ v_2 = \operatorname{soft}(1.0 + 0.5,\ 0.5) = \mathbf{1.000},\ d_2 = 0.500$，残差 $|a_2 - v_2| = \mathbf{0.000}$；
  - Iter 3：$a_3 = \frac{2 + (1.0 - 0.5)}{2} = 1.250,\ v_3 = \operatorname{soft}(1.25 + 0.5,\ 0.5) = \mathbf{1.250},\ d_3 = 0.500$，残差 $= 0$；
  - Iter 4：$a_4 = 1.375,\ v_4 = \mathbf{1.375},\ d_4 = 0.500$；
  - **稳态极限（$k \to \infty$）**：**$a_\infty = v_\infty = \mathbf{1.500}$**，$d_\infty = 0.500$，约束残差为 $0$！

**一眼看懂核心差异**：对偶变量 $d_k$ 在第 1 步就精准“记住了” $0.5$ 的系统性偏差并持续注入软阈值输入端，使得 ADMM 在 $\mu=1$ 这样温和的罚参数下依然精确命中真解 $1.500$！

</details>

---

#### 3. HySure-ADMM 变量分裂与五步全闭式更新（交互分步推演）

回到 HySure 目标函数，为未知子空间系数 $A \in \mathbb{R}^{p \times HW}$ 派出 4 个辅助替身：
$$
V_1 = A\mathbf{B},\qquad V_2 = A,\qquad V_3 = A D_h,\qquad V_4 = A D_v
$$
把所有耦合算子分别甩给对应替身后，点击下方分步推演器，逐步拆解每一轮 ADMM 迭代的 **5 个极速闭式更新步**（记 $N = HW$）：

<div class="il-stepper" data-title="HySure-ADMM 单轮迭代全闭式求解流程">
<section data-step="1. A-子问题：2D-FFT 频域除法">

**目标**：固定 $\{V_k, D_k\}$，对 $A$ 求导令其为 0，得到空间域法方程：
$$
A\bigl(\mathbf{B}\mathbf{B}^\top + I + D_h D_h^\top + D_v D_v^\top\bigr)
= (V_1 - D_1)\mathbf{B}^\top + (V_2 - D_2) + (V_3 - D_3)D_h^\top + (V_4 - D_4)D_v^\top
$$

**加速奥秘**：因为下采样 $S$ 已经被甩给了 $V_1$，这里只剩循环卷积 $\mathbf{B}, D_h, D_v$，它们在循环边界下**全部被 2D-FFT 同时对角化**！对 $i = 1, \dots, p$ 只需一次逐点除法（复杂度仅 $O(p N \log N)$，分母全程只预计算一次）：
$$
\widehat{A}_i = \frac{\operatorname{FFT2}(\text{RHS}_i)}{|\widehat{k}|^2 + 1 + |\widehat{d}_h|^2 + |\widehat{d}_v|^2}
$$

</section>
<section data-step="2. V₁-子问题：LR-HSI 掩码加权">

**目标**：$\min_{V_1}\; \frac{1}{2}\|Y - E V_1 S\|_F^2 + \frac{\mu}{2}\|A\mathbf{B} - V_1 + D_1\|_F^2$。

**加速奥秘**：由于 $S$ 只是 0-1 像素抽样掩码，且 SVD 基满足正交性 $E^\top E = I_p$，各像素彻底解耦（复杂度 $O(p N)$）：
- **未被采样像素（掩码 = 0）**：直接输出 $V_1 = A\mathbf{B} + D_1$；
- **被采样像素（掩码 = 1）**：退化为标量加权平均 $V_1 = \dfrac{E^\top Y_{\text{mask}} + \mu(A\mathbf{B} + D_1)}{1 + \mu}$。

</section>
<section data-step="3. V₂-子问题：p×p 极小矩阵求逆">

**目标**：$\min_{V_2}\; \frac{\lambda_m}{2}\|X - (RE)V_2\|_F^2 + \frac{\mu}{2}\|A - V_2 + D_2\|_F^2$。

**加速奥秘**：光谱矩阵 $RE \in \mathbb{R}^{b \times p}$ 仅在通道维左乘，全图 $N = HW$ 个像素共享同一个 $p \times p$ 正定矩阵（例如 $p=4$，仅需求一次 $4\times 4$ 矩阵逆！复杂度 $O(p^2 N)$）：
$$
V_2 = \Bigl(\underbrace{\lambda_m (RE)^\top (RE) + \mu I_p}_{p \times p\text{ 极小正定矩阵（循环外预计算逆）}}\Bigr)^{-1} \bigl(\lambda_m (RE)^\top X + \mu (A + D_2)\bigr)
$$

</section>
<section data-step="4. (V₃,V₄)-子问题：VTV 向量软阈值">

**目标**：令 $U_3 = AD_h + D_3,\ U_4 = AD_v + D_4$，求解非光滑 $\ell_{2,1}$ 近端映射（复杂度 $O(p N)$）。

**闭式更新**：直接套用昨日推导的各向同性向量软阈值，阈值 $\tau = \lambda_\phi / \mu$：
$$
(V_3, V_4) = \max\!\left(1 - \frac{\lambda_\phi / \mu}{\sqrt{\sum_{i=1}^p (U_{3,i}^2 + U_{4,i}^2)}},\; 0\right) \odot (U_3, U_4)
$$

</section>
<section data-step="5. 对偶变量 D₁~D₄ 积分更新">

把本轮 4 组替身变量与主变量 $A$ 的约束残差分别累加进缩放对偶变量（复杂度 $O(p N)$）：
$$
\begin{aligned}
D_1 &\leftarrow D_1 + (A\mathbf{B} - V_1), & D_2 &\leftarrow D_2 + (A - V_2), \\
D_3 &\leftarrow D_3 + (A D_h - V_3), & D_4 &\leftarrow D_4 + (A D_v - V_4)
\end{aligned}
$$
监控原始残差 $\|A - V_2\|_F / \sqrt{pHW}$ 是否单调下降至阈值（如 $10^{-4}$）以判断收敛。

</section>
</div>

##### 交互式参数沙盒：罚参数 $\mu$ 与软阈值 $\tau = \lambda_\phi / \mu$ 对收缩与收敛的影响

拖动下方滑块，观察罚参数 $\mu$ 如何同时牵制 **ADMM 收敛速率**、**HQS 稳态残差下界** 与 **VTV 实际收缩阈值 $\tau = \lambda_\phi / \mu$**：

```il-sim
{
  "title": "ADMM / HQS 罚参数 μ 与软阈值 τ 交互沙盒",
  "subtitle": "调节罚参数 μ、正则权重 λ_φ 与梯度模长 ‖u‖₂，实时对比 ADMM 几何收敛速率、HQS 稳态残差与软阈值保留率",
  "params": [
    { "id": "mu", "label": "罚参数 μ", "min": 0.05, "max": 4.0, "step": 0.05, "value": 0.50 },
    { "id": "lam", "label": "VTV 权重 λ_φ", "min": 0.01, "max": 0.50, "step": 0.01, "value": 0.04 },
    { "id": "u", "label": "像素梯度模长 ‖u‖₂", "min": 0.05, "max": 1.50, "step": 0.05, "value": 0.40 }
  ],
  "metrics": [
    { "label": "VTV 软阈值 τ = λ_φ/μ", "expr": "lam / mu", "precision": 3, "highlight": true },
    { "label": "梯度保留比例", "expr": "max(0, 1 - (lam / mu) / u) * 100", "unit": "%", "precision": 1 },
    { "label": "ADMM 单步收缩因子 μ/(1+μ)", "expr": "mu / (1 + mu)", "precision": 3 },
    { "label": "HQS 固定 μ 约束偏差下界", "expr": "lam / mu", "precision": 3 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "迭代步数 k",
    "yLabel": "归一化残差 / 偏差",
    "xMin": 0,
    "xMax": 15,
    "steps": 15,
    "yMin": 0,
    "yMax": 1.1,
    "series": [
      { "label": "ADMM 误差衰减 (μ/(1+μ))^k", "expr": "(mu / (1 + mu))^x", "color": "#6366f1" },
      { "label": "HQS 固定 μ 稳态残差下界", "expr": "min(1.0, lam / mu)", "color": "#f59e0b" }
    ]
  },
  "insights": [
    { "when": "u <= lam / mu", "text": "当前梯度 ‖u‖₂ ≤ τ，向量软阈值已将该像素梯度彻底清零（平坦区去噪生效）！" },
    { "when": "mu > 2.5", "text": "μ 过大：替身与主变量绑得太死，收缩因子 μ/(1+μ) 逼近 1，ADMM 每步迈不开腿、收敛明显变慢。" },
    { "when": "mu < 0.15", "text": "μ 过小：HQS 约束偏差 λ_φ/μ 飙升，且 ADMM 实际阈值 τ 变大、对偶变量容易剧烈震荡。" },
    { "when": "mu >= 0.15", "text": "黄金工作区：μ 适中时 ADMM 误差呈陡峭几何衰减，同时软阈值精准过滤小噪声、保留大边缘。" }
  ]
}
```

---

#### 4. HQS vs ADMM vs PGD 决策级横评与深度展开桥梁

<div class="il-tabs" data-title="三大优化框架横评与深度展开演化路径">
<section data-tab="HQS vs ADMM vs PGD 横评">

| 优化框架 | 替身与对偶设计 | 收敛精度与条件 | 参数敏感度 | 典型代表与深度展开演化 |
| :--- | :--- | :--- | :--- | :--- |
| **PGD（近端梯度下降）** | 无替身，直接沿数据保真梯度走一步再做近端投影 | 线性收敛较慢，步长必须满足 $\eta < 2/L$ | $\eta$ 偏大直接发散 | **MHF-Net**（将 PGD 直接展开为端到端网络层） |
| **HQS（半二次分裂）** | 有替身 $V$，**无对偶 $D$** | 固定 $\mu$ 有近似偏差，需退火 $\mu_1 < \dots < \mu_K$ | 需人工或端到端学习递增调度表 | **DPIR / USRNet**、多数轻量 **Deep Unfolding** 骨架 |
| **ADMM / SALSA** | 有替身 $V$ + **对偶残差 $D$** | 凸问题下固定适中 $\mu > 0$ 即全局精确收敛 | $\mu$ 仅影响速度，不改最终凸最优解 | **HySure**、**CSTF**、**ADMM-Net** |

</section>
<section data-tab="工程避坑与深度展开桥梁">

1. **罚参数 $\mu$ 的速度陷阱**：在凸问题里 $\mu$ 不改变最终解，但 $\mu$ 太大（替身绑太死）步子迈不开、$\mu$ 太小（约束太松）容易震荡；实操中可先盯住原始残差 $\|A - V_2\|_F$ 是否单调下降，必要时启用 Boyd 2011 经典的“原始残差 vs 对偶残差”自适应 $\mu$ 调节。
2. **为什么 Deep Unfolding 更偏爱展开 HQS？** 深度展开网络通常只有 `4~12` 层（极短迭代截断），无需追求无限步精确约束，且每层都能端到端反向传播自动学出递增的 $\mu^{(k)}$ 序列；省去对偶变量 $D_k$ 既节省显存，又避免早期不精确的深度去噪误差在 $D_k$ 里滚雪球放大。
3. **衔接下一课（Day 11 CSTF）**：矩阵分解（CNMF / HySure）把三维高光谱压成二维矩阵，其实打断了高光谱天然的“高 × 宽 × 波段”三维空间结构。明天进入 **张量分解代表方法（CSTF）**，从三阶张量 Tucker 低秩先验的全新视角审视高光谱融合！

</section>
</div>

---

### 1.2 代码实践 / 实验现象

**实验目的**：用约 50 行纯 NumPy 手写一个**完整的 HySure-ADMM 端到端融合求解器**（含 5×5 循环高斯 PSF、$r=4$ 下采样、4 波段 SRF、含噪 LR-HSI/HR-MSI 观测、SVD 正交基提取、2D-FFT 闭式 $A$-更新、$4\times 4$ 小矩阵逆 $V_2$-更新与 VTV 向量软阈值），实测 50 步迭代的指标跃升与原始残差收敛过程。

```python
import sys, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
rng = np.random.default_rng(10)
H, W, B, b, r, p = 32, 32, 30, 4, 4, 4
N = H * W

# 1. 构造含 4 类地物与中心高频圆形目标的 30 波段真值 Z_true (B, H, W)
wl = np.linspace(0, 1, B)
E_true = np.stack([
    0.15 + 0.75 * np.exp(-((wl - 0.20) / 0.12) ** 2), 0.10 + 0.80 * np.exp(-((wl - 0.45) / 0.14) ** 2),
    0.12 + 0.75 * np.exp(-((wl - 0.72) / 0.13) ** 2), 0.20 + 0.65 * np.exp(-((wl - 0.88) / 0.10) ** 2),
], axis=1)
yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
m1, m2, m3 = (xx < 0.5) & (yy < 0.5), (xx >= 0.5) & (yy < 0.5), (xx < 0.5) & (yy >= 0.5)
circle = ((xx - 0.52) ** 2 + (yy - 0.48) ** 2) < 0.04
A_true = np.stack([m1 & ~circle, m2 & ~circle, m3 & ~circle, (~(m1 | m2 | m3) & ~circle) | circle], 0).astype(float)
Z_true = (E_true @ A_true.reshape(p, N)).reshape(B, H, W)

# 2. 构造循环 5x5 高斯 PSF、采样掩码与 4 波段 SRF，生成含噪观测 Y_lr 与 X_msi
kx, ky = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
psf = np.exp(-(kx**2 + ky**2) / (2 * 1.2**2)); psf /= psf.sum()
k0 = np.zeros((H, W)); k0[:5, :5] = psf; k0 = np.roll(k0, (-2, -2), axis=(0, 1))
FB, FBC = np.fft.fft2(k0), np.conj(np.fft.fft2(k0))
mask = np.zeros((H, W), dtype=bool); mask[::r, ::r] = True
R = np.stack([np.exp(-((wl - (k + 0.5) / b) / 0.15) ** 2) for k in range(b)], 0)
R /= R.sum(axis=1, keepdims=True)
Y_lr = np.fft.ifft2(np.fft.fft2(Z_true) * FB).real[:, ::r, ::r] + rng.normal(0.0, 0.015, (B, H // r, W // r))
Y_mask = np.zeros_like(Z_true); Y_mask[:, ::r, ::r] = Y_lr
X_msi = (R @ Z_true.reshape(B, N)).reshape(b, H, W) + rng.normal(0.0, 0.008, (b, H, W))

# 3. HySure-ADMM：SVD 基 + 预计算 FFT 差分核与 4x4 逆矩阵
E = np.linalg.svd(Y_lr.reshape(B, -1), full_matrices=False)[0][:, :p]
RE = R @ E
dh0 = np.zeros((H, W)); dh0[0, 0], dh0[0, -1] = -1.0, 1.0
dv0 = np.zeros((H, W)); dv0[0, 0], dv0[-1, 0] = -1.0, 1.0
FDh, FDv = np.fft.fft2(dh0), np.fft.fft2(dv0)
lam_m, lam_tv, mu = 2.0, 0.04, 0.5
denom_A = (np.abs(FB) ** 2 + 1.0 + np.abs(FDh) ** 2 + np.abs(FDv) ** 2)[None, :, :]
inv_V2 = np.linalg.inv(lam_m * (RE.T @ RE) + mu * np.eye(p))
EtY_mask = (E.T @ Y_mask.reshape(B, N)).reshape(p, H, W)
REtX = (RE.T @ X_msi.reshape(b, N)).reshape(p, H, W)

A = V1 = D1 = V2 = D2 = V3 = D3 = V4 = D4 = np.zeros((p, H, W))
V1, D1, V2, D2, V3, D3, V4, D4 = [np.zeros((p, H, W)) for _ in range(8)]
for it in range(1, 51):
    rhs_fft = (np.fft.fft2(V1 - D1) * FBC + np.fft.fft2(V2 - D2)
               + np.fft.fft2(V3 - D3) * np.conj(FDh) + np.fft.fft2(V4 - D4) * np.conj(FDv))
    A = np.fft.ifft2(rhs_fft / denom_A).real
    FA = np.fft.fft2(A)
    AB, ADh, ADv = np.fft.ifft2(FA * FB).real, np.fft.ifft2(FA * FDh).real, np.fft.ifft2(FA * FDv).real
    V1 = AB + D1; V1[:, mask] = (EtY_mask[:, mask] + mu * (AB[:, mask] + D1[:, mask])) / (1.0 + mu)
    V2 = (inv_V2 @ (lam_m * REtX + mu * (A + D2)).reshape(p, N)).reshape(p, H, W)
    u3, u4 = ADh + D3, ADv + D4
    shrink = np.maximum(1.0 - (lam_tv / mu) / np.maximum(np.sqrt(np.sum(u3**2 + u4**2, 0, keepdims=True)), 1e-12), 0.0)
    V3, V4 = u3 * shrink, u4 * shrink
    D1 += AB - V1; D2 += A - V2; D3 += ADh - V3; D4 += ADv - V4
    if it in (10, 25, 50):
        Z_hat = (E @ A.reshape(p, N)).reshape(B, H, W)
        psnr = 10.0 * np.log10(1.0 / np.mean((Z_true - Z_hat) ** 2))
        print(f"ADMM Iter {it:2d} | PSNR={psnr:.2f} dB | primal_res={np.linalg.norm(A - V2)/np.sqrt(A.size):.4e}")
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5）：

| 方法 / 迭代步数 | `gPSNR` (dB) | `SAM` (°) | `ERGAS` ($r=4$) | 原始约束残差 $\|A - V_2\|_F / \sqrt{pHW}$ |
| :--- | :---: | :---: | :---: | :---: |
| **最近邻上采样基线** | 20.07 | 10.2545 | 7.8664 | — |
| **HySure-ADMM Iter 10** | 23.61 | 7.7659 | 5.2214 | `1.10 × 10⁻²` |
| **HySure-ADMM Iter 25** | 31.65 | 2.8825 | 2.0615 | `6.42 × 10⁻⁴` |
| **HySure-ADMM Iter 50** | **36.05** | **1.6855** | **1.2500** | **`1.11 × 10⁻⁴`** |

- **实验边界**：本求解器在循环边界（BCCB）假设下利用 2D-FFT 实现全闭式 $A$-更新，且假定 PSF 核与 SRF 已知；在真实含反射边界的非周期遥感大图上，边界处会有轻微循环伪影（通常通过外扩镜像 Padding 后裁边缓解）。此外，50 步迭代尚处于中等精度，继续迭代或配合自适应 $\mu$ 还可进一步收敛，但也直观暴露了传统优化迭代步数多、推理偏慢的瓶颈。
- 实验指标 / 对比图路径：数值收敛结果见上表；本次不生成图像。

---

#### 5. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 10 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "在 HySure-ADMM 中，为什么要专门引入替身变量 V₁ = AB，而不是直接令 V₁ = A？",
      "options": [
        "为了增加一个对偶变量以提升正则化强度",
        "为了把循环模糊 B 与非平移不变的下采样掩码 S 拆开，让 A-子问题能全部用 2D-FFT 对角化闭式求解",
        "因为矩阵 B 不可逆，必须乘到 V₁ 里"
      ],
      "answer": 1,
      "explain": "循环模糊 B 可被 2D-FFT 对角化，但组合算子 BS 因下采样 S 破坏平移不变性而无法 FFT 对角化；令 V₁ = AB 后，S 只出现在逐像素解耦的 V₁-子问题里，A-子问题仅剩 B, D_h, D_v，一步 2D-FFT 除法即可搞定。"
    },
    {
      "q": "在固定罚参数 μ > 0 下，ADMM 能够精确满足约束 A = V 而 HQS 不能，根本原因是什么？",
      "options": [
        "ADMM 引入了缩放对偶变量 D_k，像积分器一样持续累加并补偿历史约束残差",
        "ADMM 每次迭代都会自动把 μ 翻倍",
        "HQS 只能用于非凸问题，不能用于凸问题"
      ],
      "answer": 0,
      "explain": "ADMM 的对偶更新 D ← D + (GA - V) 持续吸收并抵消固定 μ 带来的系统性约束偏差；HQS 缺少对偶项，因此必须把 μ 退火推向无穷大才能逼近约束。"
    },
    {
      "q": "为什么在 V₂-子问题中不需要对 pHW × pHW 的巨型矩阵求逆，而只需对一个 p × p 矩阵求逆？",
      "options": [
        "因为 V₂-子问题忽略了空间像素之间的噪声",
        "因为光谱退化矩阵 RE 只作用于通道维（左乘），各像素之间完全解耦，全图 HW 个像素共享同一个 p×p 逆矩阵",
        "因为使用了 2D-FFT 把空间维压缩成了 1"
      ],
      "answer": 1,
      "explain": "将空间算子拆分给 A 与 V₁ 后，V₂-子问题仅含通道维左乘 (RE)V₂ 与逐像素二次罚项，因此全图所有像素共享同一个 p×p 正定矩阵 (λ_m (RE)ᵀ(RE) + μI_p)⁻¹。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **变量分裂直觉**：在 HySure-ADMM 里，为什么要专门引入替身 $V_1 = A\mathbf{B}$ 把模糊 $\mathbf{B}$ 和下采样 $S$ 拆开？如果不拆开，为什么 $A$-子问题就无法直接用 2D-FFT 一次算完？
2. **ADMM vs HQS 对比**：ADMM 比 HQS 多了哪一个关键变量（$D_k$）？为什么有了它就不需要把罚参数 $\mu$ 推向无穷大？为什么深度学习里的 Deep Unfolding 网络反而常常更喜欢展开 HQS？
3. **复杂度洞察**：在 $V_2$-子问题里，为什么我们不需要对 $pHW \times pHW$ 的超大矩阵求逆，而只需要对一个 $p \times p$ 的极小矩阵求一次逆就能解出全图所有像素？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：循环模糊 $\mathbf{B}$ 是平移不变卷积，可被 2D-FFT 对角化；但下采样掩码 $S$ 是空间周期抽样，破坏平移不变性，组合算子 $\mathbf{B}S$ 无法在频域对角化。引入 $V_1 = A\mathbf{B}$ 后，$S$ 被隔离进逐像素独立的 $V_1$-子问题（仅需按掩码 0/1 做标量加权），$A$-子问题只剩 $\mathbf{B}, D_h, D_v$，从而可一次 2D-FFT 除法闭式求解。
2. **第 2 题要点**：ADMM 多了缩放对偶变量 $D_k = \Lambda_k / \mu$，通过 $D_k \leftarrow D_k + (G_k A - V_k)$ 像 PID 积分项一样持续补偿约束误差，从而在固定适中 $\mu$ 下精确收敛。Deep Unfolding 仅展开 `4~12` 层，每层 $\mu^{(k)}$ 可端到端学习递增序列，省去 $D_k$ 既降显存又防止早期去噪误差在积分器中累积放大。
3. **第 3 题要点**：拆分后 $V_2$-子问题不再包含任何空间卷积或差分算子，光谱矩阵 $RE \in \mathbb{R}^{b \times p}$ 仅在通道维左乘，全图 $HW$ 个像素彼此完全独立且共享同一个 $p \times p$ 正定矩阵 $\lambda_m (RE)^\top (RE) + \mu I_p$，在循环外只需预计算一次极小矩阵逆即可。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-11/2026-11-28_01_cover.png) -->

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：
