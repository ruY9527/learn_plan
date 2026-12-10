# 05 CNN、感受野与计算量：拿同一把放大镜巡逻

> [导航](README.md) · [上一章](04-optimizers-lr-schedule-and-regularization.md) · [下一章](06-classic-vision-backbones-and-unet.md)。本章属于表达与工程支柱：用空间先验减少参数，同时把每层的形状与成本算清楚。

## 1. 为什么图像不宜直接摊平

一张 $224\times224\times3$ 图像有 150528 个输入。接 1000 个全连接单元需要 $150528\times1000+1000=150529000$ 个参数。每个像素位置有独立权重，邻接关系没有被结构显式利用。平移后的图像也不会自动得到对应平移的中间特征；足够数据可能学到不变性，但不是架构自带。

卷积像拿一把固定放大镜逐格巡逻：局部连接只看附近，共享权重在不同位置复用同一检测规则。局部性是先验，不是所有任务的完整答案；长程关系需要堆层、扩大核或引入全局交互。

### 1.1 数学卷积与框架互相关

数学卷积会翻转核，深度学习 `Conv2d` 通常实现互相关。输入 $X:(B,C_{in},H,W)$、核 $K:(C_{out},C_{in}/g,k_h,k_w)$、偏置 $b:(C_{out},)$。标准卷积 g=1：

$$
Y_{n,o,i,j}=b_o+\sum_{c=1}^{C_{in}}\sum_{u=0}^{k_h-1}\sum_{v=0}^{k_w-1}
K_{o,c,u,v}X_{n,c,iS_h-P_h+uD_h,jS_w-P_w+vD_w}.
$$

越界位置按填充规则处理。每个输出通道对所有输入通道的响应求和，不是一个输入通道独自产生一个输出通道。学习核时翻转可以被参数重排吸收，但手算、加载固定滤波器或讨论卷积定理时必须区分。

```mermaid
flowchart LR
  X["X：B,Cin,H,W"] --> C["每个输出核读取全部 Cin 通道"]
  K["K：Cout,Cin,Kh,Kw"] --> C
  C --> S["空间乘积求和，再跨输入通道求和"]
  S --> Y["Y：B,Cout,Hout,Wout"]
```

### 1.2 手算两通道 4×4 输入

通道 A 为从 1 到 16 按行排列的矩阵；通道 B 为全 1 的 4×4 矩阵。一个输出核的 A 切片是 $3\times3$ 全 1，B 切片是 $3\times3$ 全 2，偏置 0，步长 1、无填充。

输出尺寸为 $4-3+1=2$。A 通道四个窗口分别为：左上三行 `(1,2,3),(5,6,7),(9,10,11)`；右上 `(2,3,4),(6,7,8),(10,11,12)`；左下 `(5,6,7),(9,10,11),(13,14,15)`；右下 `(6,7,8),(10,11,12),(14,15,16)`。

| 位置 | A 的三行和 | A 总和 | B 贡献 | 最终输出 |
| :--- | :--- | :--- | :--- | :--- |
| 左上 | 6、18、30 | 54 | $9\times2=18$ | 72 |
| 右上 | 9、21、33 | 63 | 18 | 81 |
| 左下 | 18、30、42 | 90 | 18 | 108 |
| 右下 | 21、33、45 | 99 | 18 | 117 |

因此输出为 $\begin{bmatrix}72&81\\108&117\end{bmatrix}$。核参数数为 $1\times2\times3\times3=18$，四个输出各 18 次乘加，共 72 MACs。若带偏置，参数再加 1，主要 MACs 计数通常不包含偏置加法。

## 2. 尺寸、采样间隔与感受野

### 2.1 先算有效核，再算窗口起点数

空洞率 D 把核覆盖长度变成 $K_{eff}=D(K-1)+1$。对称填充 P 后可用长度为 $H+2P$，最后合法起点要求起点加有效核不越界，因此

$$
H_{out}=\left\lfloor\frac{H+2P-D(K-1)-1}{S}\right\rfloor+1.
$$

W 同样计算；非对称填充用左右或上下总和替代 2P。`same` 不能替代对框架支持范围与奇偶尺寸的检查，尤其在步长大于 1 时。

### 2.2 RF 需要跟踪 jump

令初始理论感受野 $r_0=1$、相邻特征中心在原图的间距 $j_0=1$。第 l 层有

$$
j_l=j_{l-1}S_l,\qquad
r_l=r_{l-1}+(K_l-1)D_lj_{l-1}.
$$

本层核最远两点跨了 $(K_l-1)D_l$ 个上一层采样间隔，因此增加后项。填充改变中心位置与边缘覆盖，但不会在这个递推里额外加真实信息。若要精确对齐两个分支，还要追踪第一个特征中心的偏移，不能只比较 r 和形状。

理论感受野是结构上可能影响某输出的区域；有效感受野看实际梯度或贡献，常集中于中心，但近似高斯是部分条件下的现象，不适用于所有网络、权重和输入。

### 2.3 四层网络逐项核算

输入 `(1,3,32,32)`；所有卷积不带偏置，均使用维持自身空间大小所需的 padding。池化不计 MACs，只另计比较操作。

| 层 | 配置 | 输出 | jump | RF | 参数 | 每图 MACs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 输入 | 原图 | `(1,3,32,32)` | 1 | 1 | 0 | 0 |
| Conv1 | 3→8，K3，S1，P1 | `(1,8,32,32)` | 1 | $1+2=3$ | $8×3×9=216$ | $32²×216=221184$ |
| Pool | K2，S2 | `(1,8,16,16)` | 2 | $3+1=4$ | 0 | 0 |
| Conv2 | 8→16，K3，S1，P1 | `(1,16,16,16)` | 2 | $4+2×2=8$ | $16×8×9=1152$ | $16²×1152=294912$ |
| Dilated | 16→16，K3，D2，P2 | `(1,16,16,16)` | 2 | $8+2×2×2=16$ | $16×16×9=2304$ | $16²×2304=589824$ |

总参数 $216+1152+2304=3672$，总 MACs 为 $1105920$。按一次乘和一次加各计 1 FLOP，主要 FLOPs 为 2211840。池化有 $8×16×16=2048$ 个输出，每个 2×2 窗口找最大值约需 3 次比较，共 6144 次比较，不能当成乘加混入同一口径。

两个同宽 C 的 3×3 卷积的 RF 是 5×5，权重 $18C^2$，一个 5×5 是 $25C^2$，减少 $7/25=28\%$，忽略偏置。但中间激活若存在，函数不再等价；没有非线性时也仅有受结构约束的等效大核，不能反称可以表示所有 5×5 核。

## 3. 下采样与上采样的选择

| 方法 | 机制 | 优点 | 风险与适用 |
| :--- | :--- | :--- | :--- |
| MaxPool | 窗口最大响应 | 突出局部强特征 | 丢失非最大细节，反向只路由获胜点 |
| AvgPool | 窗口均值 | 平滑、简单 | 模糊细节，仍需考虑混叠 |
| Strided Conv | 学习后按步长采样 | 可调特征提取 | 不自动实现抗混叠 |
| GAP | 每通道全空间均值 | 得到 `(B,C)`，压缩分类头 | 丢失空间定位信息 |
| 插值+Conv | 先固定规则放大再学习 | 输出尺寸明确，常用于恢复 | 插值会平滑或复制，不创造真实细节 |
| 转置卷积 | 普通卷积线性算子的转置 | 可学习上采样 | 非逆运算，重叠不均可导致棋盘格 |
| PixelShuffle | `(B,C r²,H,W)` 重排为 `(B,C,rH,rW)` | 超分常用，空间重排 | 通道需整除，子像素相位可能不一致 |

转置卷积一维输出长度为 $(H_{in}-1)S-2P+D(K-1)+\text{output\_padding}+1$。`output_padding` 用来消除形状歧义，不等于在图像周围补一圈真实像素。核大小不能被步长整除时，某些输出接收更多重叠贡献；即使整除，学习权重也可能产生周期伪影。插值+卷积可减少部分重叠问题，但要用实际图像检查伪影与频谱。

## 4. 卷积变体与成本公式

1×1 核在每个位置混合通道，$Y_{n,o,i,j}=\sum_cW_{o,c}X_{n,c,i,j}$，不直接扩大空间 RF。空洞卷积插入采样间隔扩大覆盖，不增加核参数；重复相同空洞模式可能形成网格采样盲点。分组卷积只在组内连接，要求输入与输出通道满足整除条件。

深度可分离卷积先每输入通道独立空间卷积，再用 1×1 混合：权重数 $K^2C_{in}+C_{in}C_{out}$，标准卷积是 $K^2C_{in}C_{out}$。同输出空间下计算量比也为

$$
\frac{K^2C_{in}+C_{in}C_{out}}{K^2C_{in}C_{out}}
=\frac1{C_{out}}+\frac1{K^2}.
$$

K=3、$C_{out}=64$ 时比值为 $1/64+1/9=0.126736$，约节约 7.89 倍，而非所有场景都固定 9 倍。它限制了通道空间联合表达，实际时延还受内存访问、算子实现与并行度影响。

| 层 | 权重参数，不含 bias | MACs，不含 batch |
| :--- | :--- | :--- |
| Linear d→m | dm | dm |
| 标准卷积 | $K^2C_{in}C_{out}$ | $H_oW_oK^2C_{in}C_{out}$ |
| 分组 g | $K^2C_{in}C_{out}/g$ | 上式除 g |
| 深度可分离 | $K^2C_{in}+C_{in}C_{out}$ | $H_oW_o(K^2C_{in}+C_{in}C_{out})$ |

```mermaid
flowchart TD
  A["要解决哪种成本或结构问题"] --> B["跨通道压缩：1×1"]
  A --> C["不降采样扩大覆盖：空洞"]
  A --> D["减少连接：分组、Depthwise+Pointwise"]
  A --> E["提高空间尺寸：插值卷积、转置、PixelShuffle"]
```

## 5. 代码实验：数值、形状、RF、参数与计时

独立运行。`audit_sequential` 只对可按顺序展开的局部 Conv/Pool 网络给出精确 RF；任意模块可用 hook 看叶层形状和参数，但分支、残差与全局注意力的 RF 不能盲目按执行次序递推。该工具对不支持的算子直接拒绝，避免输出貌似精确的错误数字。

```python
import numpy as np
import time
import torch
from torch import nn
torch.set_num_threads(1)

x = torch.stack([torch.arange(1., 17).reshape(4, 4), torch.ones(4, 4)])[None]
k = torch.stack([torch.ones(3, 3), 2 * torch.ones(3, 3)])[None]
out = nn.functional.conv2d(x, k)
torch.testing.assert_close(out[0, 0], torch.tensor([[72., 81.], [108., 117.]]))

def shape_audit(model, x):
    handles = []
    def hook(name):
        def show(module, inputs, output):
            print(name, tuple(output.shape),
                  'own params', sum(p.numel() for p in module.parameters(recurse=False)))
        return show
    for name, module in model.named_modules():
        if not list(module.children()):
            handles.append(module.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            return model(x)
    finally:
        for h in handles:
            h.remove()

def audit_sequential(model, x):
    rf, jump, total = 1, 1, 0
    for layer in model:
        x = layer(x)
        if isinstance(layer, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            def first(v):
                return v[0] if isinstance(v, tuple) else v
            kernel = first(layer.kernel_size)
            stride = first(layer.stride or layer.kernel_size)
            dilation = first(getattr(layer, 'dilation', 1))
            rf += (kernel - 1) * dilation * jump
            jump *= stride
        elif not isinstance(layer, (nn.ReLU, nn.Identity, nn.BatchNorm2d)):
            raise ValueError('此 RF 工具不支持该算子：' + type(layer).__name__)
        params = sum(p.numel() for p in layer.parameters())
        macs = 0
        if isinstance(layer, nn.Conv2d):
            macs = x.shape[-2] * x.shape[-1] * layer.weight.numel()
        total += macs
        print(type(layer).__name__, tuple(x.shape), 'RF', rf, 'jump', jump,
              'params', params, 'MACs/image', macs)
    return rf, total

model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.MaxPool2d(2),
                      nn.Conv2d(8, 16, 3, padding=1, bias=False),
                      nn.Conv2d(16, 16, 3, padding=2, dilation=2, bias=False))
rf, macs = audit_sequential(model, torch.randn(1, 3, 32, 32))
assert (rf, macs) == (16, 1105920)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data = torch.randn(8, 32, 64, 64, device=device)
standard = nn.Conv2d(32, 64, 3, padding=1, bias=False).to(device)
separable = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
                          nn.Conv2d(32, 64, 1, bias=False)).to(device)
for net in [standard, separable]:
    net.eval()
    with torch.inference_mode():
        for _ in range(10):
            net(data)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(30):
            net(data)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    print('params', sum(p.numel() for p in net.parameters()),
          'milliseconds', (time.perf_counter() - start) * 1000 / 30)
shape_audit(model, torch.randn(1, 3, 32, 32))
```

## 6. 卷积反向也可以按“同一个权重被用了多少次”理解

先看一维互相关，输入 x=(1,2,3)，核 w=(2,-1)，步长1，输出 y=(0,1)。若上游梯度 g=(4,5)，核第一元素在两个位置分别乘输入1和2，所以 $g_{w_0}=4×1+5×2=14$；第二元素分别乘2和3，所以 $g_{w_1}=4×2+5×3=23$。输入第一项只参与第一窗口，梯度8；中间输入参与两个窗口，梯度 $4(-1)+5(2)=6$；最后输入只参与第二窗口，梯度-5。总输入梯度是(8,6,-5)。

二维、多通道与 batch 只是增加求和轴：同一个核元素在所有样本、所有合法空间位置上共享，因此权重梯度汇总这些位置贡献；输入梯度把覆盖它的所有输出贡献相加。转置卷积对应的正是这个对输入的线性反传结构。反向并不会为每个空间位置生成独立核，否则就失去了共享权重的模型定义。

这个例子也提示调试方法：先用一个通道、无填充、极小输入验证数值，再增加通道与 stride。一次同时改变 dilation、groups 和 padding，错误输出即使形状正确也很难定位。

对于边缘位置，零填充的数值是人为引入的，不是观测像素；因此边缘输出看到的真实图像证据少于中心。恢复任务中填充规则可能影响边缘伪影，比较时应保持一致。

## 7. 避坑专栏

1. 同一形状不保证像素中心对齐，分支融合还要考虑采样偏移。
2. dilation 不是把可学习核变大，而是在采样位置之间拉开间距；参数数目不变。
3. 参数量只数权重，计算量还要乘空间位置和 batch；两者不能互相替代。
4. FLOPs 与 MACs 的口径要明示，比较论文表格前先确认一次乘加算 1 还是 2。
5. GPU 计时需预热并同步，否则测到的可能只是异步任务入队时间。
6. 理论 RF 覆盖全图不意味着模型真的均匀使用全图，需用梯度或干预观察有效依赖。

## 8. 六道自测与答案

1. **问：H=15、K=3、D=2、P=2、S=2，输出多少？** 答：有效核为 5，$\lfloor(15+4-5)/2\rfloor+1=8$。
2. **问：为什么 1×1 不扩大 RF？** 答：递推增量含 K-1，K=1 时为 0；它只混合同一空间位置的通道。
3. **问：32→64 的 3×3 标准与可分离参数多少？** 答：标准 18432；可分离为 $32×9+32×64=2336$，无偏置。
4. **问：池化后 jump=2，后接 K3、D2 增加多少 RF？** 答：增加 $(3-1)×2×2=8$，不能只加 2。
5. **问：转置卷积是普通卷积的逆吗？** 答：不是。它实现对应线性算子的转置，原算子可能丢失信息且不可逆。
6. **问：可分离卷积 MACs 低却更慢是否矛盾？** 答：不矛盾。硬件吞吐、内存带宽、kernel 启动与算子融合都会影响实测时延。
