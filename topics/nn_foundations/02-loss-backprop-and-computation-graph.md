# 02 损失、计算图与反向传播：一次精确的责任追溯

> [导航](README.md) · [上一章](01-perceptron-mlp-and-activations.md) · [下一章](03-training-dynamics-init-and-norm.md)。本章是优化支柱的核心：完整计算 Forward → Loss → Backward → SGD，并用纯 NumPy 复现。

## 1. 损失先定义“什么算做错”

一次产品失败后，责任追溯需要统一衡量损失，再判断每道工序改变一点会带来多少影响。反向传播计算的就是局部敏感度，不是道德责任；梯度可能为负，也依赖当前参数和数据。改变损失，追溯的方向就会改变。

### 1.1 回归损失的尾部决定离群点权重

令残差 $r=\hat y-y$，下表用单元素形式；多元素批量目标需声明 reduction。

| 损失 | 公式 | 对预测的导数 | 取舍 |
| :--- | :--- | :--- | :--- |
| 半平方误差 | $r^2/2$ | r | 大误差强惩罚，易受离群点影响 |
| MAE | $\vert r\vert $ | 正侧 1，负侧 -1 | 尾部鲁棒，零点取次梯度 |
| Huber | 小残差 $r^2/2$，大残差 $\delta(\vert r\vert -\delta/2)$ | 小残差 r，大残差 $\delta\operatorname{sign}(r)$ | 二次中心、线性尾部 |
| Smooth L1 | $\vert r\vert <\beta$ 时 $r^2/(2\beta)$，否则 $\vert r\vert -\beta/2$ | 中心 $r/\beta$，尾部符号 | 与 Huber 差一个尺度约定 |
| Charbonnier | $\sqrt{r^2+\epsilon^2}$ | $r/\sqrt{r^2+\epsilon^2}$ | 平滑近似 L1，常用于恢复 |

例如 $r=10$，半平方损失梯度为 10，而 $\delta=1$ 的 Huber 梯度仅为 1。鲁棒不是忽略错误，而是限制单个极端样本对更新的支配。图像恢复还可能使用 SSIM 的局部亮度/对比度/结构比较，以及光谱角 SAM：$\arccos(\hat s^Ts/(\|\hat s\|\|s\|))$。SAM 对光谱方向敏感，对整体尺度不敏感，零范数与接近端点的 arccos 梯度都需处理；这些目标不能替代像素误差的全部信息。

### 1.2 分类与对比损失

二分类 logits $z$ 的稳定 BCE 为

$$
\ell(z,y)=\max(z,0)-zy+\log(1+e^{-|z|}).
$$

这与 $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$ 数学等价，却避免先计算饱和概率。多分类 CE 为 $-z_y+\operatorname{logsumexp}(z)$。Focal Loss 用 $-(1-p_t)^\gamma\log p_t$ 降低易分样本权重，另可加类别权重 $\alpha_t$；它不自动修复错误采样、标签噪声或阈值选择。

余弦嵌入学习使相似样本方向更接近、不相似样本分离。InfoNCE 对一个锚点 q、正样本 $k_+$ 和候选集合定义

$$
\ell=-\log\frac{e^{\operatorname{sim}(q,k_+)/\tau}}
{\sum_j e^{\operatorname{sim}(q,k_j)/\tau}}.
$$

正样本必须包含在分母中；候选定义、温度与假负样本都会影响目标含义。不能只看到交叉熵形式，就忽略其采样假设。

## 2. 计算图只做三件事：缓存、乘局部导数、汇总

### 2.1 标量门的工作方式

加法 $s=a+b$ 对两输入导数都是 1，上游梯度 g 原样分发。乘法 $s=ab$ 传给 a 的是 gb，传给 b 的是 ga，因此要记住前向的 a、b。Max 门把梯度传给获胜输入；并列时需要选择次梯度规则。ReLU 在零点不具有经典导数，常实现为取 0。

例如 $a=2,b=-3,c=7$，$u=ab=-6$，$v=u+c=1$，$L=\max(0,v)=1$。反向 $g_L=1$、$g_v=1$、$g_u=g_c=1$，最后 $g_a=-3$、$g_b=2$。若改为 $c=5$，v=-1，ReLU 把整条上游梯度截断为 0。

```mermaid
flowchart LR
  A["a=2；梯度 -3"] --> M["乘法 u=-6；梯度 1"]
  B["b=-3；梯度 2"] --> M
  M --> S["加法 v=1；梯度 1"]
  C["c=7；梯度 1"] --> S
  S --> R["ReLU L=1；反向种子 1"]
```

前向缓存的激活通常是训练显存的大项；还包括参数、梯度、优化器状态与临时工作区。反向按逆拓扑顺序处理，让下游所有路径先把贡献汇总，再传给上游。Autograd 自动执行同一规则，不会替你判断目标是否合理。

### 2.2 全连接与 ReLU 的矩阵反传

设 $X:(B,d)$、$W:(d,h)$、$b:(h,)$，$Z=XW+b:(B,h)$，上游 $G=\partial L/\partial Z$。从 $Z_{ij}=\sum_kX_{ik}W_{kj}+b_j$ 出发：对固定 $W_{kj}$，只有同一输出 j 的各样本依赖它，导数为 $X_{ik}$，故 $\partial L/\partial W_{kj}=\sum_iG_{ij}X_{ik}$。对固定输入 $X_{ik}$，所有输出 j 都依赖它，因此是 $\sum_jG_{ij}W_{kj}$。于是

$$
\nabla_WL=X^TG:(d,h),\quad
\nabla_bL=\sum_iG_{i,:}:(h,),\quad
\nabla_XL=GW^T:(B,d).
$$

ReLU $H=\max(0,Z)$ 保持形状 `(B,h)`，反向 $\nabla_ZL=\nabla_HL\odot\mathbf1[Z>0]$。偏置是广播复制到 B 行，反向就要把这些行求和，这称为对广播的归约。

### 2.3 Softmax 与交叉熵为何化成 p-y

单个样本 $p_i=e^{z_i}/S$，$S=\sum_ke^{z_k}$。对 $z_j$ 使用商法则：

$$
\frac{\partial p_i}{\partial z_j}
=\frac{\mathbf1[i=j]e^{z_i}S-e^{z_i}e^{z_j}}{S^2}
=p_i(\mathbf1[i=j]-p_j).
$$

标签 $y:(K,)$ 是 one-hot 或和为 1 的软分布，$L=-\sum_iy_i\log p_i$。沿所有 i 相加：

$$
\frac{\partial L}{\partial z_j}
=-\sum_i\frac{y_i}{p_i}p_i(\mathbf1[i=j]-p_j)
=-y_j+p_j\sum_i y_i=p_j-y_j.
$$

批均值目标再除以 B，得到 $G=(P-Y)/B:(B,K)$。不要在 CE 层除 B 后又在线性层除一次。若标签总和不是 1，最后一步不成立；加权损失也要按它自己的 reduction 推导。

```mermaid
flowchart LR
  X["X：B,d"] --> Z["Z1=XW1+b1：B,h"]
  Z --> H["H=ReLU(Z1)：缓存掩码"]
  H --> O["Z2=HW2+b2：B,K"]
  O --> L["稳定 CE：标量"]
  L --> G["G2=(P-Y)/B"]
  G --> V["gW2=H转置 G2；gH=G2 W2转置"]
  V --> U["G1=gH 乘掩码；gW1=X转置 G1"]
```

## 3. 一次完整两层网络手算

取行输入 $X=(1,0.5)$，标签 $Y=(1,0)$，学习率 0.1：

$$
W_1=\begin{bmatrix}0.2&-0.4\\0.6&0.8\end{bmatrix},\ b_1=(0.1,0.2),\quad
W_2=\begin{bmatrix}0.3&-0.2\\0.4&0.1\end{bmatrix},\ b_2=(0.1,-0.1).
$$

前向第一层：$z_{11}=1(0.2)+0.5(0.6)+0.1=0.6$，$z_{12}=1(-0.4)+0.5(0.8)+0.2=0.2$，所以 $H=(0.6,0.2)$。输出第一项为 $0.6(0.3)+0.2(0.4)+0.1=0.36$，第二项为 $0.6(-0.2)+0.2(0.1)-0.1=-0.2$。

减最大值后指数为 $(1,e^{-0.56})=(1,0.57120906)$，概率为 $(0.63645254,0.36354746)$，损失 $-\log0.63645254=0.45184543$。

令 $a=0.36354746$，输出梯度为 $G_2=(-a,a)$。第二层的四个梯度依次是 $0.6(-a)$、$0.6a$、$0.2(-a)$、$0.2a$，即

$$
\nabla W_2=\begin{bmatrix}-0.21812848&0.21812848\\-0.07270949&0.07270949\end{bmatrix},\quad
\nabla b_2=(-0.36354746,0.36354746).
$$

传回隐藏层第一项 $(-a)0.3+a(-0.2)=-0.5a=-0.18177373$，第二项 $(-a)0.4+a(0.1)=-0.3a=-0.10906424$。两预激活均正，ReLU 不改梯度。因此

$$
\nabla W_1=\begin{bmatrix}-0.18177373&-0.10906424\\-0.09088686&-0.05453212\end{bmatrix},\quad
\nabla b_1=(-0.18177373,-0.10906424).
$$

所有参数同时用旧梯度更新，不能先改 W2 再算前层梯度：

$$
W'_1=\begin{bmatrix}0.21817737&-0.38909358\\0.60908869&0.80545321\end{bmatrix},\quad
b'_1=(0.11817737,0.21090642),
$$

$$
W'_2=\begin{bmatrix}0.32181285&-0.22181285\\0.40727095&0.09272905\end{bmatrix},\quad
b'_2=(0.13635475,-0.13635475).
$$

以未舍入数重算，$H'=(0.64089909,0.22453945)$，logits 为 $(0.43405270,-0.25769307)$，概率 $(0.66635517,0.33364483)$，新损失 0.40593246，低于旧值。这是这组参数和步长的结果，不意味着任意学习率都下降。

## 4. 中心差分：用前向检查反向

泰勒展开 $f(\theta+\epsilon)=f+\epsilon f'+\epsilon^2f''/2+O(\epsilon^3)$，而 $f(\theta-\epsilon)=f-\epsilon f'+\epsilon^2f''/2+O(\epsilon^3)$。相减除 $2\epsilon$ 后二次项消去，误差为 $O(\epsilon^2)$。过小的 epsilon 又放大浮点消减误差，因此 float64 常用约 $10^{-5}$，并试相邻数量级。

相对误差可用 $\|g_n-g_a\|/(\|g_n\|+\|g_a\|+10^{-12})$。目标小于 $10^{-7}$，同时检查绝对误差；接近零的梯度不适合单独用逐元素相对误差判断。ReLU 拐点两侧属于不同线性区，中心差分可能不等于实现所选次梯度，所以先选远离零的输入。

## 5. 纯 NumPy 实验：模块、梯度检验、螺旋训练

独立保存为 Python 脚本，只有 NumPy 依赖。训练数据每类 200 点，低噪声螺旋；96% 指这个固定训练集的拟合验收，不是测试泛化。代码完整包含三种层和 mini-batch SGD。

```python
import numpy as np

class Linear:
    def __init__(self, din, dout, rng):
        self.W = rng.normal(0, np.sqrt(2 / din), (din, dout))
        self.b = np.zeros(dout)
    def forward(self, x):
        self.x = x
        return x @ self.W + self.b
    def backward(self, g):
        self.dW = self.x.T @ g
        self.db = g.sum(axis=0)
        return g @ self.W.T

class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return np.maximum(x, 0)
    def backward(self, g):
        return g * self.mask

class SoftmaxCrossEntropy:
    def forward(self, z, y):
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        self.p, self.y = np.exp(logp), y
        return -logp[np.arange(len(y)), y].mean()
    def backward(self):
        g = self.p.copy()
        g[np.arange(len(self.y)), self.y] -= 1
        return g / len(self.y)

class MLP:
    def __init__(self, width=128, seed=7):
        rng = np.random.default_rng(seed)
        self.a, self.r, self.b = Linear(2, width, rng), ReLU(), Linear(width, 3, rng)
        self.ce = SoftmaxCrossEntropy()
    def logits(self, x):
        return self.b.forward(self.r.forward(self.a.forward(x)))
    def loss(self, x, y):
        return self.ce.forward(self.logits(x), y)
    def backward(self):
        self.a.backward(self.r.backward(self.b.backward(self.ce.backward())))
    def pairs(self):
        return [(self.a.W, self.a.dW), (self.a.b, self.a.db),
                (self.b.W, self.b.dW), (self.b.b, self.b.db)]

def gradient_check():
    net = MLP(width=5)
    # 正偏置使检验点与 ReLU 拐点保持距离。
    net.a.b[:] = 2
    x = np.array([[0.2, -0.1], [-0.3, 0.4], [0.1, 0.5]])
    y = np.array([0, 1, 2])
    net.loss(x, y)
    net.backward()
    worst = 0
    for p, analytic in net.pairs():
        analytic = analytic.copy()
        numeric = np.zeros_like(p)
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + 1e-5
            plus = net.loss(x, y)
            p[idx] = old - 1e-5
            minus = net.loss(x, y)
            p[idx] = old
            numeric[idx] = (plus - minus) / 2e-5
        err = np.linalg.norm(numeric - analytic) / (
            np.linalg.norm(numeric) + np.linalg.norm(analytic) + 1e-12)
        worst = max(worst, err)
    print('gradient relative error', worst)
    assert worst < 1e-7

def spiral(seed=7):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for cls in range(3):
        r = np.linspace(0.15, 1, 200)
        angle = np.linspace(0, 3.5, 200) + cls * 2 * np.pi / 3
        angle += rng.normal(0, 0.04, 200)
        xs.append(np.c_[r * np.sin(angle), r * np.cos(angle)])
        ys.append(np.full(200, cls))
    return np.concatenate(xs), np.concatenate(ys)

gradient_check()
x, y = spiral()
net, rng = MLP(), np.random.default_rng(9)
for step in range(14000):
    idx = rng.choice(len(y), 64, replace=False)
    loss = net.loss(x[idx], y[idx])
    net.backward()
    lr = 0.4 / (1 + step / 7000)
    for p, g in net.pairs():
        p -= lr * g
    if step % 3500 == 0:
        print(step, 'batch loss', loss,
              'train acc', (net.logits(x).argmax(1) == y).mean())
acc = (net.logits(x).argmax(1) == y).mean()
print('final train accuracy', acc)
assert acc >= 0.96, '检查训练预算、数据或反向实现'
```

如果修改层宽或噪声使验收失败，先确认梯度检验，再观察完整训练损失，随后区分容量不足、优化不足与数据重叠。测试集应另用独立随机噪声或新样本生成，避免把反复调参后的训练准确率当作泛化结果。

训练结果还应保存具体的数据生成参数、种子、步数和最后一次完整集评估，而不是只抄最高准确率。改变噪声后若类别在同一坐标附近重叠，即使梯度完全正确也可能无法达到原验收值；此时需要区分数据不可分与实现错误。加入独立验证集后，可观察训练继续提高而验证停滞，借此连接后续泛化章节。

## 6. 避坑专栏

1. 单边差分是一阶截断误差，不能直接套用中心差分的精度预期。
2. CE 已平均，线性层只汇总路径贡献；重复除 B 会让有效学习率缩小 B 倍。
3. 每层缓存对应最近一次前向，训练反向之前不要插入另一批验证前向覆盖缓存。
4. 更新必须在全部梯度算完后统一执行，提前修改权重会让梯度混用两个参数时刻。
5. 不在 ReLU 零点检验经典导数，先确认微扰前后激活掩码不变。
6. 梯度检验用小网络和少量数据，完整训练则看拟合与泛化；二者验收不同问题。

## 7. 六道自测与答案

1. **问：$L=x^2+x$ 在 x=2 的梯度？** 答：平方支路贡献 4，直连支路贡献 1，共 5。只保留最后使用路径会错成 1 或 4。
2. **问：两层例子隐藏梯度为何用旧 W2？** 答：链式法则求的是同一次前向对应的导数，参数更新后函数已经变化，不能再混入原计算图。
3. **问：均匀三分类初始 CE？** 答：真类概率 1/3，损失 $-\log(1/3)=\log3=1.098612$。随机 logits 非零时不要求精确等于它。
4. **问：Softmax logits 梯度各分量和为何为零？** 答：$\sum_j(p_j-y_j)=1-1=0$，与所有 logits 同加常数不改概率的一维不变方向一致。
5. **问：梯度检验通过可以证明模型没 Bug 吗？** 答：只能说明被检验点上实现的损失与反向一致。标签错位、错误任务定义或泄漏仍可能同时出现在两者中。
6. **问：为什么训练缓存通常比推理多？** 答：反向需要输入、激活与局部状态；推理无需保留整条反向链。但实际峰值还取决于优化器、工作区、批量和算子实现。
