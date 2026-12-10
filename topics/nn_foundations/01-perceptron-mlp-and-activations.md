# 01 感知机、MLP 与激活：先折叠空间，再画分界线

> [导航](README.md) · [上一章](00-math-and-tensor-foundations.md) · [下一章](02-loss-backprop-and-computation-graph.md)。本章属于表达能力支柱：回答线性分类器的边界在哪里，以及非线性如何突破它。

## 1. 只能切一刀的厨师

四块蛋糕摆在正方形四角，对角线两块属于同一类。厨师只能用一条直线切开桌面，怎样旋转刀都无法把两种颜色完全分开。隐藏层像先把桌布折一下，使同类移动到便于切分的位置。真实网络不是随意折纸，而是“仿射变换与逐元素非线性”的可微复合。

### 1.1 人工神经元与三种输出

M-P 阈值模型把加权刺激与阈值比较。感知机写成 $z=w^Tx+b$，$x,w\in\mathbb R^d$，输出 $\mathbf1[z>0]$。$w$ 是分界面法向量，$b$ 决定平移；原点到边界的距离为 $|b|/\|w\|_2$，前提是 $w\ne0$。错误样本标签取 $y\in\{-1,1\}$ 时，经典感知机更新 $w\leftarrow w+\eta yx$、$b\leftarrow b+\eta y$，目的是修正有符号间隔。阶跃几乎处处导数为零，现代多层网络改用更适合梯度学习的激活。

线性回归直接输出实数；逻辑回归输出 $p=\sigma(z)$ 解释二分类概率；互斥多分类使用 logits $z\in\mathbb R^K$ 与 Softmax：

$$
p_i=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)},\qquad \tau>0.
$$

温度越小，分布通常越尖；温度越大，越接近均匀。概率有解释不代表已经校准：置信度与实际正确率的吻合仍需在独立数据上检查。多标签问题允许多个类别同时为真，通常每类一个 Sigmoid，不能强制 Softmax 总和为 1。

### 1.2 手算稳定 Softmax

对 `[1000,1001,999]` 直接求指数会超过常见浮点范围。给每项减共同常数 $c$，分子分母同时乘 $e^{-c}$，比值不变。取最大值 $c=1001$，得到 `[-1,0,-2]`：

$$
e^{-1}=0.36787944,\quad e^0=1,\quad e^{-2}=0.13533528,
\quad S=1.50321472.
$$

于是 $p=(0.24472847,0.66524096,0.09003057)$，三项和为 1。若温度不为 1，应对 $z/\tau$ 做同样处理。交叉熵可直接写作 $-z_y+\log\sum_j e^{z_j}$，再用 $\log\sum_j e^{z_j}=c+\log\sum_je^{z_j-c}$；不要先把极小概率下溢为 0，再对它取对数。

## 2. XOR：证明做不到，再构造做得到

### 2.1 代数反证

设单个感知机对 `(0,1)`、`(1,0)` 输出 1，对 `(0,0)`、`(1,1)` 输出 0，采用正类严格大于零的规则。四个条件分别为

$$
b\le0,\quad w_2+b>0,\quad w_1+b>0,\quad w_1+w_2+b\le0.
$$

将中间两式相加，得 $w_1+w_2+2b>0$；由最后一式和第一式又有 $w_1+w_2+2b\le b\le0$，矛盾。所以不存在这样的直线，不是训练时间或优化器不足。XOR 是线性模型局限的示例；历史上的 AI 寒冬有资金、算力与预期等多重原因，不能归因于一个逻辑问题。

### 2.2 两个 ReLU 隐藏单元的精确构造

令行输入 $x:(1,2)$，取

$$
W_1=\begin{bmatrix}1&1\\1&1\end{bmatrix},\quad
b_1=(0,-1),\quad
W_2=\begin{bmatrix}1\\-2\end{bmatrix},\quad b_2=0.
$$

隐藏层为 $h=(\max(0,x_1+x_2),\max(0,x_1+x_2-1))$，输出 $s=h_1-2h_2$。这给出恰为 0 或 1 的值，用 $s>0.5$ 分类。

| 输入 | 两个预激活 | ReLU 后的 h | 输出计算 | XOR |
| :--- | :--- | :--- | :--- | :--- |
| `(0,0)` | `(0,-1)` | `(0,0)` | $0-2\times0=0$ | 0 |
| `(0,1)` | `(1,0)` | `(1,0)` | $1-2\times0=1$ | 1 |
| `(1,0)` | `(1,0)` | `(1,0)` | $1-2\times0=1$ | 1 |
| `(1,1)` | `(2,1)` | `(2,1)` | $2-2\times1=0$ | 0 |

原来对角线分布的正类在隐藏空间重合于 `(1,0)`，两种负类分别在 `(0,0)` 与 `(2,1)`；直线 $h_1-2h_2=0.5$ 可以分开。此构造证明“存在”，不保证随意初始化和训练都能找到相同权重。

```mermaid
flowchart LR
  A["四角 XOR：输入空间无法一刀分开"] --> B["h1=ReLU(x1+x2)"]
  A --> C["h2=ReLU(x1+x2-1)"]
  B --> D["新坐标 h1,h2"]
  C --> D
  D --> E["s=h1-2h2；阈值 0.5"]
```

## 3. 深度提供组合，但不提供训练保证

两层无激活网络为 $Y=(XW_1+b_1)W_2+b_2=X(W_1W_2)+(b_1W_2+b_2)$。矩阵维度分别为 $X:(B,d)$、$W_1:(d,h)$、$W_2:(h,m)$；复合后仍是一个仿射层。叠 100 层仍然如此，参数化和优化地形可能改变，表达函数类却没有获得非线性。

万能近似定理的一类版本说明：在适当非线性与足够宽度下，单隐藏层可以在紧集上以任意精度近似连续函数。它不保证宽度实用、训练可达、样本需求小或分布外泛化好。深网络偏爱的理由是复用层次结构：先组合局部边缘，再组合部件，再组合对象；某些函数用深结构可显著节约宽度。

ReLU 网络在不同激活开关组合内是仿射函数；越过某个预激活等于零的边界后，局部公式改变。因此增加层数能产生复杂分段区域。但“区域数随深度指数增长”是特定条件下的表达上界或构造现象，不意味着每个训练后的网络都用满这些区域。

## 4. 激活函数的选型与导数

| 激活 | 公式与关键导数 | 优点 | 局限与典型用途 |
| :--- | :--- | :--- | :--- |
| Sigmoid | $\sigma(x)=1/(1+e^{-x})$；$\sigma'=\sigma(1-\sigma)\le1/4$ | 概率、门控 | 两侧饱和，隐藏输出非零中心 |
| Tanh | $\tanh x$；$1-\tanh^2x$ | 输出零中心，适合部分循环结构 | 大幅值仍饱和 |
| ReLU | $\max(0,x)$；正侧导数 1 | 计算简单，稀疏 | 负侧零梯度，常见 CNN |
| LeakyReLU | $\max(\alpha x,x)$ | 负侧保留斜率 | 固定斜率需选择，不能消除所有训练问题 |
| PReLU | 同上，$\alpha$ 可学习 | 可调负侧响应 | 增加参数，应监测其尺度 |
| ELU | 正侧 x，负侧 $\alpha(e^x-1)$ | 平滑负输出 | 负侧深饱和仍有小梯度 |
| GELU | $x\Phi(x)$；$\Phi(x)+x\phi(x)$ | 平滑门控，常见 Transformer | 计算比 ReLU 复杂，不保证任务上必优 |
| SiLU | $x\sigma(x)$；$\sigma+x\sigma(1-\sigma)$ | 平滑，负侧非单调 | 特征尺度影响门控 |
| SwiGLU | $[\mathrm{SiLU}(XW_g)\odot(XW_v)]W_o$ | 乘法门控，两支路选择信息 | 是前馈模块，不是单个逐元素函数 |

SwiGLU 中 $X:(B,L,D)$，$W_g,W_v:(D,M)$、$W_o:(M,D)$，两条支路均为 `(B,L,M)`，逐元素相乘后再投影。若要和普通 FFN 公平比较，应控制参数量，而不是机械保持相同中间宽度。

Sigmoid 的非零中心输出会使下一层梯度的一些分量相关，但不能笼统保证所有任务都产生之字形；曲率、输入相关性与优化器也起作用。GELU/SiLU 平滑、非单调，使弱负输入可携带连续信息，不过“更平滑”本身不是性能证明。

```mermaid
flowchart TD
  S["饱和激活：Sigmoid、Tanh"] --> R["正侧不饱和：ReLU"]
  R --> L["负侧留梯度：LeakyReLU、PReLU、ELU"]
  R --> G["平滑门控：GELU、SiLU"]
  G --> W["双支路乘法门控：SwiGLU"]
```

### 4.1 Dead ReLU 是怎样形成的

设 $z=wx+b$，所有训练样本都满足 $z<0$。ReLU 的局部导数全为 0，于是 $\partial L/\partial w=\sum_i(\partial L/\partial h_i)\mathbf1[z_i>0]x_i=0$，$b$ 的梯度也为零。大更新可能把整个输入分布推到负侧；过负偏置、分布变化也会造成此现象。

“死”是相对于当前样本分布而言。如果上游层改变输入，或存在动量/衰减等额外更新，预激活仍可能重新进入正侧。监测时应统计一个数据集上每个单元的激活比例，单个 batch 的零值不等于永久死亡。减小学习率、检查初始化或换负侧有斜率的激活，都要通过对照验证。

## 5. 双月牙实验：隔离非线性的作用

本块独立运行，需 `numpy torch scikit-learn matplotlib`。固定划分、初值种子、优化步数，比较线性复合、ReLU、GELU。图保存为 `moons.png`；验证集只评估，决策边界网格不是训练数据。

```python
import numpy as np
import torch
from torch import nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(1)
X, y = make_moons(n_samples=800, noise=0.12, random_state=7)
xt, xv, yt, yv = train_test_split(X, y, test_size=0.25,
                                 random_state=7, stratify=y)
xt, xv = torch.tensor(xt).float(), torch.tensor(xv).float()
yt, yv = torch.tensor(yt).long(), torch.tensor(yv).long()
xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 180),
                     np.linspace(-1, 1.6, 180))
grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()]).float()
fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, activation in zip(axes, [nn.Identity, nn.ReLU, nn.GELU]):
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(2, 32), activation(),
                          nn.Linear(32, 32), activation(), nn.Linear(32, 2))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for step in range(600):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(xt), yt)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        acc = (model(xv).argmax(1) == yv).float().mean().item()
        labels = model(grid).argmax(1).numpy().reshape(xx.shape)
    print(activation.__name__, 'val accuracy', acc)
    ax.contourf(xx, yy, labels, alpha=0.25)
    ax.scatter(xv[:, 0], xv[:, 1], c=yv, s=7)
    ax.set_title(f'{activation.__name__}: {acc:.3f}')
fig.tight_layout()
fig.savefig('moons.png', dpi=130)

# 一次过大的更新将原本活跃的神经元推到负侧。
layer = nn.Linear(1, 1)
with torch.no_grad():
    layer.weight.fill_(1)
    layer.bias.fill_(1)
data = torch.ones(8, 1)
opt = torch.optim.SGD(layer.parameters(), lr=10)
opt.zero_grad()
nn.functional.relu(layer(data)).square().mean().backward()
opt.step()
opt.zero_grad()
h = nn.functional.relu(layer(data))
h.square().mean().backward()
print('dead fraction', (h == 0).float().mean().item(),
      'gradient', layer.weight.grad.item())
assert layer.weight.grad.item() == 0
```

最后一个例子可手算：初始 $z=2$，损失 $z^2=4$，对权重和偏置梯度都是 4。学习率 10 后 $w=b=-39$，新 $z=-78$，ReLU 输出与后续梯度都是零。它是确定构造的机制演示，不是“大学习率总会杀死所有单元”的经验断言。

## 6. 避坑专栏

1. `CrossEntropyLoss` 输入原始 logits；先 Softmax 会使损失作用于概率再作 log-softmax，优化目标已经改变。
2. `BCEWithLogitsLoss` 同样接收 logits；多标签任务使用浮点标签与同形输出，互斥分类通常使用整型类别索引。
3. 去掉激活再加层，不能恢复 XOR 表达能力；应先看函数类，再讨论优化器。
4. 隐藏层 Sigmoid 连乘容易衰减梯度，但门控位置的 Sigmoid 有明确作用，不能一律删除。
5. 不要仅根据一个 batch 的零值率宣布神经元死亡；跨多个 batch 统计单元响应。
6. 比较激活时控制种子、宽度、训练预算；SwiGLU 有额外投影，参数量尤其需要对齐。

## 7. 六道自测与答案

1. **问：AND 可线性分吗？** 答：取 $w=(1,1)$、$b=-1.5$，只有 `(1,1)` 得到 0.5，其他输入分别为 -1.5、-0.5、-0.5，所以可以。
2. **问：XOR 构造中第二隐藏偏置改为 0 会怎样？** 答：两隐藏单元完全相同，$s=h-2h=-h$，四个输入均不超过 0，阈值 0.5 下全为负类，失去必要的折点。
3. **问：Softmax 加常数为何不变？** 答：每项分子分母共同乘同一指数因子；只给一个 logit 加常数则会改变相对概率。
4. **问：ReLU 正侧导数 1 能保证深层梯度不消失吗？** 答：不能。梯度还乘权重矩阵及各层掩码；权重奇异值小或有效路径被屏蔽仍可衰减。
5. **问：万能近似保证有限样本泛化吗？** 答：不保证。它讨论函数近似存在性，数据覆盖、算法、正则和分布变化都是另一个层面。
6. **问：负输入一定被 GELU 清零吗？** 答：不是。$x\Phi(x)$ 对有限负 x 通常仍为负且非零；远负侧趋近零。它与硬阈值 ReLU 的路径不同。
