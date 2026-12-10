# 04 优化器、学习率与正则：下山的步法与泛化的约束

> [导航](README.md) · [上一章](03-training-dynamics-init-and-norm.md) · [下一章](05-cnn-fundamentals-and-receptive-field.md)。本章连接优化与泛化：训练更快和验证更好是两个要分别测量的目标。

## 1. 浓雾山谷里的三种装备

SGD 只看脚下斜率，狭长谷地里容易跨谷震荡。Momentum 像带惯性的滚球，相反方向的梯度部分抵消，同方向逐渐积累。自适应方法给不同坐标不同油门，但它不是提前看见最优点；大梯度可能代表曲率，也可能代表异常样本。Warmup 像先热身，Cosine 像接近终点逐步收小步长，这些策略需要与训练预算一起确定。

全批量梯度用完整训练集，方向稳定但一次更新成本大；单样本 SGD 噪声大；mini-batch 用并行计算折中。无偏随机梯度还依赖合理采样。梯度噪声可以影响泛化，但不保证 batch 越小越好。

## 2. 优化器公式与约定

以下参数 $\theta_t\in\mathbb R^P$，梯度 $g_t$ 同形，逐元素操作标为 $\odot$；初始状态均为零。

| 方法 | 状态与更新 | 优点 | 代价与适用边界 |
| :--- | :--- | :--- | :--- |
| SGD | $\theta_t=\theta_{t-1}-\eta g_t$ | 简单，低状态成本 | 对尺度和曲率敏感 |
| Momentum | $u_t=\beta u_{t-1}+g_t$，$\theta_t=\theta_{t-1}-\eta u_t$ | 平滑噪声，沿一致方向加速 | 可能越过最优点 |
| NAG | 在 $\theta_{t-1}-\eta\beta u_{t-1}$ 处算梯度再更新动量 | 提前修正惯性方向 | 实现有等价重参数化，需对齐约定 |
| AdaGrad | $s_t=s_{t-1}+g_t^2$，步长除以 $\sqrt{s_t}+\epsilon$ | 适合稀疏特征尺度 | 累积量不忘记历史，步长持续衰减 |
| RMSProp | $v_t=\rho v_{t-1}+(1-\rho)g_t^2$ | 遗忘远期梯度 | 超参数影响尺度估计 |
| Adam | 一阶、二阶 EMA 与偏差修正 | 原型与复杂模型常用 | 两份状态，步长仍需调节 |
| AdamW | Adam 梯度步外独立衰减参数 | 明确控制参数收缩 | 衰减与训练时长共同作用 |

Adam 完整式为

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
$$

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\quad
\hat v_t=\frac{v_t}{1-\beta_2^t},\quad
\theta_t=\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

若梯度均值稳定为 $\mu$，从零递推可得 $E[m_t]=(1-\beta_1)\mu\sum_{k=0}^{t-1}\beta_1^k=(1-\beta_1^t)\mu$，所以除该因子。二阶矩同理；训练中分布变化时，这不是精确无偏估计所有时变过程的保证。

### 2.1 Adam 中 L2 为什么不等于 AdamW

目标增加 $\lambda\|\theta\|_2^2/2$，梯度变为 $g+\lambda\theta$。普通无动量 SGD 用它更新是 $(1-\eta\lambda)\theta-\eta g$，恰好等价一次乘法衰减。Adam 却把这个和送入一、二阶状态：$m$ 和 v 都被正则梯度改变，尤其每坐标分母不同，不能移出为一个统一的收缩因子。

即使把预条件矩阵 $D_t$ 暂时固定，耦合更新也是 $\theta-\eta D_tg-\eta\lambda D_t\theta$；解耦更新是 $\theta-\eta D_tg-\eta\lambda\theta$。除非 $D_t=I$ 或满足特殊条件，两者不同。AdamW 使用后一种形式，工程上常把偏置和归一化参数放入不衰减组，这是一种需要明确记录的策略，不是所有任务的数学定理。

```mermaid
flowchart LR
  S["SGD"] --> M["Momentum"] --> N["Nesterov"]
  S --> A["AdaGrad"] --> R["RMSProp"]
  M --> D["Adam：一阶与二阶矩"]
  R --> D
  D --> W["AdamW：解耦衰减"]
```

## 3. 病态二次曲面前两步手算

取 $f(x,y)=0.05x^2+5y^2$，梯度 $(0.1x,10y)$，起点 `(10,1)`，$\eta=0.1$。曲率为 `(0.1,10)`，比为 100；起点两个梯度 `(1,10)` 的比实际为 10，不能混称 100。

SGD：第一步 `(10,1)-0.1(1,10)=(9.9,0)`；第二步梯度 `(0.99,0)`，得到 `(9.801,0)`。动量取 $\beta=0.9$、无 dampening：第一步速度 `(1,10)`，坐标同 SGD；第二步速度 $0.9(1,10)+(0.99,0)=(1.89,9)$，得到 `(9.711,-0.9)`。惯性让 y 越过谷底，并非每一步都更优。

Adam 取 $\beta_1=0.9,\beta_2=0.999$，手算暂忽略极小 epsilon。第一步 $m_1=(0.1,1)$、$v_1=(0.001,0.1)$，修正为 `(1,10)` 与 `(1,100)`，更新 `(9.9,0.9)`。

第二步梯度 `(0.99,9)`，$m_2=(0.189,1.8)$，$v_2=(0.0019791,0.1809)$。修正分母分别为 0.19 和 0.001999，故 $\hat m_2=(0.99473684,9.47368421)$、$\hat v_2=(0.99004502,90.49524762)$。逐坐标相除得到约 `(0.999725,0.995878)`，第二步坐标约 `(9.80002746,0.80041223)`。Adam 缩小初始尺度差异，但缓轴收敛速度与最终精度仍要看长期轨迹。

## 4. 调度器：先规定按什么时钟走

| 调度 | 数学或触发方式 | 调用频率 | 适用与限制 |
| :--- | :--- | :--- | :--- |
| Warmup | 前 T_w 步线性升到峰值 | 通常每优化步 | 缓和初期更新，不是所有模型必需 |
| StepLR | 每若干 epoch 乘 gamma | 通常每 epoch | 简单清楚，拐点较突然 |
| Cosine | $\eta_{min}+\frac12(\eta_{max}-\eta_{min})(1+\cos(\pi t/T))$ | 与 T 单位一致 | 需要预定训练预算 |
| OneCycle | 先升后降，可同时调动量 | 每优化步 | 不能按 epoch 误调用 |
| Plateau | 验证指标停止改善才衰减 | 验证后 | 需传入正确方向的指标 |

梯度累积时，一个优化步可能包含多个 micro-batch，调度步数要按实际参数更新计。恢复训练需要恢复 scheduler 状态，否则曲线与原运行不同。先 `optimizer.step()` 再推进通常的调度器，Plateau 则在验证结束后传指标。

## 5. 泛化：不要把拟合训练集当作终点

平方误差下，固定输入处的期望预测误差可分解为偏差平方、估计方差与不可约噪声。该经典分解依赖任务和期望定义，不能机械套到每个深网络指标。训练与验证都差可能欠拟合或管线有错；训练好、验证差可能过拟合、分布漂移或泄漏检测不当，曲线只是排查入口。

L1 等高线为菱形，在约束接触坐标轴角点时常产生零系数；L2 球面光滑，更倾向连续收缩。一般 SGD 加 L1 不一定得到精确零，近端软阈值更直接实现稀疏解。

### 5.1 Dropout 的完整期望手算

训练时 $\tilde h_i=m_ih_i/(1-p)$，$m_i\sim\operatorname{Bernoulli}(1-p)$。$E[\tilde h_i]=h_i$，但 $\operatorname{Var}(\tilde h_i)=p h_i^2/(1-p)$，所以均值保持不等于每次输出相同，也不保证后续非线性输出的期望相同。

取 $h=(2,-4)$、p=0.5，四种独立掩码 `(0,0),(0,1),(1,0),(1,1)` 各概率 1/4，对应输出 `(0,0),(0,-8),(4,0),(4,-8)`。逐坐标平均为 `(2,-4)`；推理使用原 h，不再缩放。

### 5.2 增强、软标签与停止规则

翻转和裁剪注入空间先验；颜色抖动注入一定颜色不变性，但医学、遥感等任务颜色或光谱可能是标签信息，必须确认先验成立。Mixup 用 $\tilde x=\lambda x_a+(1-\lambda)x_b$，标签也做同一凸组合；CutMix 用空间区域替换并按实际面积混合标签。重建任务若只变输入不变目标，可能制造错误监督，几何增强通常需要同步。

Label smoothing 取 $y'_k=(1-\alpha)y_k+\alpha/K$，减少无限放大真类 logit 的压力；它不是修复所有校准问题的方法。Early stopping 只用验证集决定停止与选模型，测试集最后使用一次，避免反复窥视后的选择偏差。

```mermaid
flowchart TD
  A["检查训练与验证曲线"] --> B["两者都高：查管线、容量、优化"]
  A --> C["训练下降验证上升：查过拟合与分布"]
  A --> D["震荡或 NaN：查数值、步长、梯度"]
  C --> E["控制变量试衰减、增强、Dropout"]
  B --> F["先单 batch 拟合，再扩大数据"]
```

## 6. 代码实验室

### 6.1 四种优化器在同一曲面比较

独立运行，停止条件明确为 `f<0.001` 或达到 4000 步；AdamW 加衰减后目标行为改变，不应仅把步数差解释为优化算法优劣。

```python
import numpy as np
import torch
torch.set_num_threads(1)
for name in ['SGD', 'Momentum', 'Adam', 'AdamW']:
    p = torch.tensor([10., 1.], requires_grad=True)
    if name == 'SGD':
        opt = torch.optim.SGD([p], lr=0.1)
    elif name == 'Momentum':
        opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
    elif name == 'Adam':
        opt = torch.optim.Adam([p], lr=0.1)
    else:
        opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.01)
    for step in range(4000):
        opt.zero_grad()
        loss = 0.05 * p[0] ** 2 + 5 * p[1] ** 2
        if loss.item() < 0.001:
            break
        loss.backward()
        opt.step()
    print(name, step, p.detach().tolist(), 'objective', loss.item())
```

### 6.2 CIFAR-10 小子集四组对照

保存为 `regularization_lab.py`。默认合成数据只验证四组训练流程；使用 `--cifar --download` 才下载并运行真实 CIFAR-10，已有数据可只传 `--cifar`。打印训练、验证损失与 gap，不预填实验结果。第四组同时改变增强和调度，属于组合方案；若要分别归因，应另加单因素组。

```python
import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader, Subset
from contextlib import nullcontext

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cifar', action='store_true')
    ap.add_argument('--download', action='store_true')
    ap.add_argument('--epochs', type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    if args.cifar:
        from torchvision.datasets import CIFAR10
        from torchvision import transforms as T
        plain = T.ToTensor()
        aug = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), plain])
        tr = CIFAR10('data', train=True, download=args.download, transform=plain)
        ta = CIFAR10('data', train=True, download=False, transform=aug)
        va = CIFAR10('data', train=False, download=args.download, transform=plain)
        train_plain, train_aug = Subset(tr, range(1024)), Subset(ta, range(1024))
        valid = Subset(va, range(512))
    else:
        x = torch.randn(384, 3, 32, 32)
        y = (x.mean((1, 2, 3)) > 0).long()
        train_plain = train_aug = TensorDataset(x[:256], y[:256])
        valid = TensorDataset(x[256:], y[256:])
        print('synthetic pipeline check; not CIFAR performance')
    for name, wd, drop, combined in [('base', 0., 0., False),
                                     ('decay', 0.01, 0., False),
                                     ('dropout', 0., 0.3, False),
                                     ('augment_cosine', 0., 0., True)]:
        torch.manual_seed(11)
        model = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
                              nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                              nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                              nn.Dropout(drop), nn.Linear(32, 10))
        groups = [{'params': [p for p in model.parameters() if p.ndim > 1], 'weight_decay': wd},
                  {'params': [p for p in model.parameters() if p.ndim == 1], 'weight_decay': 0.}]
        opt = torch.optim.AdamW(groups, lr=0.003)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        loader = DataLoader(train_aug if combined else train_plain, batch_size=64,
                            shuffle=True, generator=torch.Generator().manual_seed(13))
        for epoch in range(args.epochs):
            model.train()
            for x, y in loader:
                opt.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(model(x), y).backward()
                opt.step()
            if combined:
                sched.step()
        def evaluate(ds):
            model.eval()
            total, correct, count = 0., 0, 0
            with torch.no_grad():
                for x, y in DataLoader(ds, batch_size=128):
                    z = model(x)
                    total += nn.functional.cross_entropy(z, y, reduction='sum').item()
                    correct += (z.argmax(1) == y).sum().item()
                    count += len(y)
            return total / count, correct / count
        tl, ta = evaluate(train_plain)
        vl, va = evaluate(valid)
        print(name, 'train loss/acc', tl, ta, 'val loss/acc', vl, va, 'loss gap', vl - tl)

if __name__ == '__main__':
    main()
```

## 7. 避坑专栏

1. 不能把 Adam 的 weight decay 数值直接视为 AdamW 中同等强度的独立衰减；状态更新不同。
2. 记录调度器单位，batch、epoch 和 optimizer step 不混用。
3. 验证使用确定性预处理与 eval，不能让随机增强和 Dropout 混入模型选择噪声。
4. 正则化过强会导致欠拟合；不是看到 gap 就无限增大衰减。
5. 多组比较使用同样划分、预算与种子，组合增强组不能证明其中某个因素单独有效。
6. 训练准确率和验证准确率需在同一评估模式下比较，否则 Dropout 本身就能制造差距。

## 8. 六道自测与答案

1. **问：本例动量第二步 y 为何 -0.9？** 答：当前 y 梯度已为 0，但旧速度 10 乘 0.9 后仍为 9，再走 -0.1×9，因此过冲。
2. **问：Adam 首步修正后各坐标更新幅值接近什么？** 答：忽略 epsilon 时接近学习率乘梯度符号，因为 $g/\sqrt{g^2}=\operatorname{sign}(g)$。
3. **问：Dropout 保期望就等价于无 Dropout 吗？** 答：不。它增加方差并改变后续非线性的输入分布，$E[f(\tilde h)]$ 通常不等于 $f(E[\tilde h])$。
4. **问：L1 为什么更易稀疏？** 答：约束几何有轴角，最优接触更易发生在部分坐标零处；近端更新对小系数直接阈值为零。
5. **问：验证损失最低后还应继续看测试集调参吗？** 答：不应。验证负责选择，测试只用于最终独立评价，否则测试集变成另一个验证集。
6. **问：CNN 一定选 SGD，Transformer 一定选 AdamW？** 答：不是。它们是常用起点，应按任务、预算、稳定性与受控验证结果选择。
