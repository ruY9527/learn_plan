# 00 数学与张量：把公式变成可检查的数据流

> [返回导航](README.md) · 下一章：[感知机与激活](01-perceptron-mlp-and-activations.md)。本章连接表达、优化和工程三根支柱：用形状描述模型，用导数解释学习，用张量实现检验。

## 1. 矩阵如何揉动空间

一张彩纸上的点原本纠缠在一起。矩阵把整张纸一起拉伸、旋转、剪切或投影；非线性才允许进一步折叠不同区域。这个比喻的边界是：矩阵只能做保持加法与数乘的线性变换，不能凭空把直线弯成曲线。偏置让原点移动，得到仿射变换。

### 1.1 张量的每个轴都要有名字

标量是单个温度，向量是一条样本的特征，矩阵可以是一批样本，高阶张量则保留更多结构。图像 $X\in\mathbb R^{B\times C\times H\times W}$ 中，$B$ 是样本数，$C$ 是通道，$H,W$ 是空间位置。序列 $S\in\mathbb R^{B\times L\times D}$ 中，$L$ 是 token 数，$D$ 是每个 token 的特征数。大小相同的轴也不能任意交换：两张 RGB 图像的 batch 轴与通道轴没有相同语义。

对批量线性层，采用 $Y=XW+b$：$X:(B,d)$，$W:(d,m)$，$b:(m,)$，$Y:(B,m)$。固定输出列 $j$，就是每一行输入与 $W$ 的第 $j$ 列做点积。固定输入特征 $k$，又可写成外积求和：

$$
Y=\sum_{k=1}^{d} X_{:,k}W_{k,:}+\mathbf 1_Bb^T.
$$

每个外积都是 $(B,1)(1,m)=(B,m)$；这解释了为什么输入特征对每个输出都有贡献。列视角则是输出列由输入各列线性组合。行、列、外积三种看法描述的是同一个运算。

点积 $a^Tb=\|a\|_2\|b\|_2\cos\theta$ 同时反映长度与方向，因此未经归一化的点积分数不等于纯粹的角度相似度。将 $a,b$ 都除以各自 L2 范数后才得到余弦相似度。零向量没有定义良好的夹角，代码需要稳定项并理解其含义。

### 1.2 广播：隐形复制器也会复制错误

广播从末轴向前比较：轴相等或其中一个为 1 才可兼容；缺失轴按 1 处理。`(B,m)+(m,)` 合理地给每个样本加同一偏置。`(B,1)-(B,)` 却先把后者看成 `(1,B)`，得到 `(B,B)`。代码没报错，任务已经改变。预测和标签相减前先断言 `pred.shape == target.shape`，比事后调学习率有效。

```mermaid
flowchart LR
  A["图像 B,C,H,W"] --> B["flatten 空间：B,C,HW"]
  B --> C["transpose：B,HW,C"]
  C --> D["线性投影：B,L,D；L=HW"]
  E["序列 B,L,D"] --> F["最后一维 Linear：B,L,M"]
  E --> G["沿 L 聚合：B,D"]
```

### 1.3 范数、SVD 与狭长峡谷

| 量 | 定义 | 几何与训练含义 |
| :--- | :--- | :--- |
| L1 | $\sum_i \vert x_i\vert $ | 菱形单位球，惩罚可促进稀疏 |
| L2 | $\sqrt{\sum_i x_i^2}$ | 欧氏长度，常用于梯度裁剪 |
| L∞ | $\max_i \vert x_i\vert $ | 最大坐标幅值，检查极值 |
| Frobenius | $\sqrt{\sum_{ij}W_{ij}^2}$ | 把矩阵展开后的 L2 范数 |
| 谱范数 | $\sigma_{\max}(W)$ | 最大方向放大倍率，约束梯度传播 |

实矩阵 $W\in\mathbb R^{m\times d}$ 有 SVD：$W=U\Sigma V^T$。$V^T$ 换输入坐标，$\Sigma$ 沿正交方向拉伸，$U$ 换输出坐标。方阵的特征向量满足 $Wv=\lambda v$，但非对称矩阵的特征值可能为复数，也未必有正交特征基；不能把特征值与奇异值混用。

若 $W$ 满列秩，其二范数条件数为 $\kappa_2(W)=\sigma_{\max}/\sigma_{\min}$。最小二乘 $f(w)=\frac12\|Xw-y\|_2^2$ 的梯度为 $X^T(Xw-y)$，Hessian 为 $X^TX:(d,d)$，其特征值是 $X$ 的奇异值平方。于是病态输入可能使优化条件数进一步平方。

对 $f(a,b)=\frac12(a^2+100b^2)$，梯度为 $(a,100b)$。取学习率 0.015，更新是 $a'=0.985a$、$b'=-0.5b$：沿陡轴反复跨过谷底，缓轴却慢慢前进。稳定要求每个曲率方向满足 $|1-\eta\lambda|<1$，即 $0<\eta<2/\lambda_{\max}$。归一化、预条件和自适应步长都与这个困难相关，但不会自动使非凸目标变成凸函数。

## 2. 求导不是猜转置：先确定变化怎样传递

### 2.1 负梯度为什么最快

对可微标量函数 $f(x)$，$x\in\mathbb R^d$，小位移 $\Delta$ 满足

$$
f(x+\Delta)=f(x)+\nabla f(x)^T\Delta+o(\|\Delta\|_2).
$$

固定 $\|\Delta\|_2=\epsilon$，柯西不等式给出 $\nabla f^T\Delta\ge-\epsilon\|\nabla f\|_2$，等号在 $\Delta=-\epsilon\nabla f/\|\nabla f\|_2$ 时成立。所以负梯度是欧氏距离下的局部最速下降方向。步子太大时高阶项不能忽略；换一种距离约束，最速方向也会改变。

向量函数 $g:\mathbb R^d\to\mathbb R^m$ 的 Jacobian 为 $J_{ij}=\partial g_i/\partial x_j$，形状 $(m,d)$。损失对输入的列梯度满足 $\nabla_xL=J^T\nabla_gL:(d,m)(m,1)$。Hessian 是标量函数梯度的 Jacobian：正特征值对应局部向上曲率，负特征值对应向下曲率，同时有正负常见于鞍点；仅看梯度为零不能判断极小值。

### 2.2 分支、矩阵与形状匹配

若 $u=x^2$，$v=3x$，$L=u+v$，则 $dL/dx=(dL/du)(du/dx)+(dL/dv)(dv/dx)=2x+3$。一个变量被重复使用时，各条路径都贡献梯度，必须相加。

对 $Y=XW+b$，设上游梯度 $G=\partial L/\partial Y:(B,m)$。元素公式为 $Y_{ij}=\sum_kX_{ik}W_{kj}+b_j$，因此

$$
\frac{\partial L}{\partial W_{kj}}=\sum_iG_{ij}X_{ik},\quad
\frac{\partial L}{\partial X_{ik}}=\sum_jG_{ij}W_{kj},\quad
\frac{\partial L}{\partial b_j}=\sum_iG_{ij}.
$$

合并后是 $\nabla_WL=X^TG:(d,m)$、$\nabla_XL=GW^T:(B,d)$、$\nabla_bL=\sum_iG_{i,:}:(m,)$。形状是必要检查，但形状正确不代表数值必然正确；方阵情况下，错转置尤其隐蔽。

### 2.3 手算一：一个矩阵层的完整责任分配

本例采用列向量，与批量行向量约定通过转置对应。给定

$$
x=\begin{bmatrix}2\\-1\end{bmatrix},\quad
W=\begin{bmatrix}1&3\\-2&0.5\end{bmatrix},\quad y=Wx.
$$

第一行 $1\times2+3\times(-1)=-1$；第二行 $-2\times2+0.5\times(-1)=-4.5$。因此 $y=(-1,-4.5)^T$，$L=\frac12(1+20.25)=10.625$。先有 $\nabla_yL=y:(2,1)$，再有

$$
\nabla_WL=y x^T=
\begin{bmatrix}-2&1\\-9&4.5\end{bmatrix},\qquad
\nabla_xL=W^Ty=
\begin{bmatrix}-1+9\\-3-2.25\end{bmatrix}=
\begin{bmatrix}8\\-5.25\end{bmatrix}.
$$

第一行第一列的梯度 -2 表示把 $W_{11}$ 增大一个很小的正量，损失局部下降；它不是“权重应该直接变成 -2”。更新仍需学习率。梯度形状分别与 $y,W,x$ 一致。

## 3. 损失函数来自概率假设

### 3.1 MLE：从“让数据更可能”到“最小化误差”

固定样本 $(x_i,y_i)$，模型给条件概率 $p_\theta(y_i|x_i)$。假设样本条件独立，联合似然为乘积；取负对数将乘积变为求和，优化不改变最优点。

回归假设 $y_i=\mu_\theta(x_i)+\varepsilon_i$，$\varepsilon_i\sim\mathcal N(0,\sigma^2)$ 且固定同方差，则

$$
-\log p_\theta(y_i|x_i)=\frac12\log(2\pi\sigma^2)+\frac{(y_i-\mu_\theta(x_i))^2}{2\sigma^2}.
$$

去掉不依赖参数的项，再乘正数 $2\sigma^2/B$，就得到 MSE。若方差也要学习，$\log\sigma$ 项不能删除；若噪声厚尾，平方损失对离群点可能过敏。

二分类 $y\in\{0,1\}$，伯努利概率为 $p^y(1-p)^{1-y}$。负对数为 $-y\log p-(1-y)\log(1-p)$。多分类 one-hot 向量 $y\in\{0,1\}^K$，$\sum_ky_k=1$，概率为 $\prod_kp_k^{y_k}$，负对数为 $-\sum_ky_k\log p_k$。Softmax 保证 $p_k>0$ 且和为 1，但具体训练实现应直接接收 logits，以便稳定计算 log-sum-exp。

### 3.2 天气预报的码长

罕见事件需要更长的编码，理想信息量为 $I(p)=-\log p$。以真实分布 $p$ 出现的事件，用针对 $q$ 设计的编码，平均码长为交叉熵 $H(p,q)=-\sum_ip_i\log q_i$；若编码正好匹配真实分布，则是熵 $H(p)$。多花的平均码长为

$$
D_{\mathrm{KL}}(p\|q)=\sum_ip_i\log\frac{p_i}{q_i}=H(p,q)-H(p).
$$

KL 非负但不对称，也不是距离。若 $p_i>0$ 而 $q_i=0$，KL 为无穷；$p_i=0$ 的项按连续极限取 0。自然对数给 nat，若改用以 2 为底则是 bit，不能混算单位。

### 3.3 手算二：同样自信，方向不同

给 $p=(0.8,0.2)$、$q_1=(0.7,0.3)$、$q_2=(0.2,0.8)$。所需自然对数是 $\log0.8=-0.223144$、$\log0.2=-1.609438$、$\log0.7=-0.356675$、$\log0.3=-1.203973$。

| 量 | 逐项计算 | 结果 |
| :--- | :--- | :--- |
| $H(p)$ | $0.8(0.223144)+0.2(1.609438)$ | 0.500402 |
| $H(p,q_1)$ | $0.8(0.356675)+0.2(1.203973)$ | 0.526135 |
| $H(p,q_2)$ | $0.8(1.609438)+0.2(0.223144)$ | 1.332179 |
| $D_{KL}(p\|q_1)$ | $0.526135-0.500402$ | 0.025732 |
| $D_{KL}(p\|q_2)$ | $1.332179-0.500402$ | 0.831777 |

保留未舍入值计算差。错误分布的额外码长大得多。“自信猜错”在概率趋近 0 时受到对数发散惩罚，不能把它描述为对概率的指数增长。

## 4. Tensor 不只有 shape，还有存储方式

`dtype` 决定数值类型，`device` 决定 CPU/GPU，`stride` 表示沿某轴前进一步需要在底层存储跨过几个元素。连续 `(2,3)` 矩阵通常 stride 为 `(3,1)`；转置后 `(3,2)` 的 stride 为 `(1,3)`，并未复制数据。

`view` 要求目标形状与当前 stride 兼容，转置后直接展平通常不兼容；`reshape` 会在必要时复制，因此能完成该操作，但不承诺零拷贝。`contiguous()` 在已经连续时可返回自身，否则创建连续副本。不要把“不连续”当成错误：很多算子正常支持它。

### 4.1 Autograd 的动态责任网

叶张量通常是直接创建且需要梯度的参数；非叶张量由运算得到，有 `grad_fn`。每次前向根据实际执行的操作建图，反向从标量损失的导数 1 出发，按逆拓扑顺序传播。非标量输出调用 `backward` 需要提供上游向量。默认只把叶张量梯度积累到 `.grad`，非叶要用 `retain_grad()` 才保留。

```mermaid
flowchart LR
  X["叶 x 与 W：requires_grad"] --> M["前向 y=Wx：缓存输入"]
  M --> L["L=平方和/2；反向种子 1"]
  L --> G["反向 gy=y"]
  G --> GW["gW=gy 乘 x 转置"]
  G --> GX["gx=W 转置乘 gy"]
  GW --> A["叶参数 grad 累加"]
```

累加是有用途的：一个有效 batch 可分成几个微批，分别反向后统一更新；共享参数在不同路径上的贡献也要相加。但跨优化步不清零会把过去的梯度误当成本步梯度。RNN 的时间反传在图内汇总共享权重贡献，截断 BPTT 则需要显式 `detach` 隐状态，二者不能混为一谈。

| 操作 | 作用域与用途 | 需要注意 |
| :--- | :--- | :--- |
| `x.detach()` | 返回与 x 共享存储的脱图张量 | 修改共享数据可能影响原张量 |
| `torch.no_grad()` | 区域内不记录反向图 | 不会自动切换 BN/Dropout 模式 |
| `torch.inference_mode()` | 推理时进一步减少追踪开销 | 所建张量有更强限制，不宜用于后续需反传的计算 |

## 5. 代码实验室

### 5.1 循环、向量化与内存布局

独立运行本块；计时只比较本机此次执行，矩阵规模较小，不代表所有工作负载。

```python
import time
import numpy as np
import torch

rng = np.random.default_rng(7)
a, b = rng.normal(size=(64, 64)), rng.normal(size=(64, 64))
t0 = time.perf_counter()
c = np.zeros((64, 64))
for i in range(64):
    for j in range(64):
        for k in range(64):
            c[i, j] += a[i, k] * b[k, j]
print('loop seconds', time.perf_counter() - t0)
for name, run in [('numpy', lambda: a @ b),
                  ('torch', lambda: torch.from_numpy(a) @ torch.from_numpy(b))]:
    run()  # 预热，不把首次初始化混入主要计时
    t0 = time.perf_counter()
    out = run()
    print(name, time.perf_counter() - t0, tuple(out.shape))
    np.testing.assert_allclose(np.asarray(out), c, atol=1e-10)
x = torch.arange(6).reshape(2, 3)
y = x.T
print('stride', x.stride(), y.stride(), 'flat', y.reshape(-1))
print('broadcast bug', (torch.ones(4, 1) - torch.ones(4)).shape)
```

### 5.2 不用 Linear、optim 的线性回归

两组使用相同初值，唯一变量是是否清零。错误组出现何种轨迹由实际输出判断；积累不必每次都立刻爆炸。

```python
import numpy as np
import torch
torch.set_num_threads(1)
torch.manual_seed(7)
x = torch.linspace(-1, 1, 64).reshape(-1, 1)
y = 3 * x + 2
for clear in [True, False]:
    w = torch.tensor([[0.0]], requires_grad=True)
    b = torch.tensor([0.0], requires_grad=True)
    for step in range(100):
        pred = x @ w + b
        assert pred.shape == y.shape
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= 0.1 * w.grad
            b -= 0.1 * b.grad
        if clear:
            w.grad = None
            b.grad = None
    print('clear', clear, 'w,b,loss', w.item(), b.item(), loss.item())
    if clear:
        assert abs(w.item() - 3) < 0.01
```

## 6. 避坑专栏：让错误尽早显形

1. 标签 `(N,)` 与回归预测 `(N,1)` 广播成 `(N,N)`；明确统一为同形，再计算损失。
2. 对需要梯度的叶张量原地加法会报错；参数更新放在 `no_grad`，中间激活不要随意覆盖，反向可能需要旧值。
3. 多次 `backward` 默认累加；每个优化步开始清零，只有刻意设计的梯度累积保留它。
4. 把带图损失存入历史列表会保留图引用；记录 `loss.item()`，若需保存预测，用 `pred.detach().cpu()`。
5. `.float()`、`.to(device)` 可能产生非叶结果；创建参数时直接设置 dtype/device，或确认被优化器注册的叶参数。
6. 用低精度中心差分会受到舍入噪声影响；核验导数时选 float64，并避开不可导拐点。

## 7. 六道自测与完整答案

1. **问：`(3,1,5)+(4,5)` 输出什么？** 答：后者视为 `(1,4,5)`，三轴依次兼容，结果 `(3,4,5)`。若第一项改为 `(3,2,5)`，中轴 2 与 4 不兼容，报错。
2. **问：$X:(7,3)$、$W:(3,2)$，为何偏置梯度要沿 batch 求和？** 答：每个样本的同一输出通道都用了同一个 $b_j$，链式法则把七条路径相加。结果为 `(2,)`；是否除 7 由损失是否已取均值决定。
3. **问：梯度为零就是最小值吗？** 答：不是。$f(a,b)=a^2-b^2$ 在原点梯度零，Hessian 为对角 `(2,-2)`，沿两个方向分别上升与下降，是鞍点。
4. **问：MSE 一定意味着数据服从高斯吗？** 答：选择 MSE 可按高斯同方差似然解释，但使用者也可能只是选择平方误差；这不证明真实噪声分布是高斯，残差诊断仍有必要。
5. **问：手算例一把 $x_1$ 增加 $10^{-4}$，损失约变化多少？** 答：一阶项为 $8\times10^{-4}$，精确差还含二阶项；因为损失为二次式，二阶项为 $\frac12(1^2+(-2)^2)10^{-8}=2.5\times10^{-8}$。
6. **问：`eval()` 能关闭梯度吗？** 答：不能。它切换 BN、Dropout 等模块行为；验证通常还要 `no_grad` 或 `inference_mode`。反过来，`no_grad` 也不会冻结 BN 运行统计。

下一章把这些形状与梯度规则装进第一个真正解决非线性问题的网络。
