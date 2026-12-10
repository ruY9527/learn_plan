# 06 视觉骨干与 U-Net：复用特征，也保住像素细节

> [导航](README.md) · [上一章](05-cnn-fundamentals-and-receptive-field.md) · [下一章](07-sequence-rnn-attention-and-transformer.md)。本章连接表达、优化与工程：通过结构复用降低深层学习困难，并按任务保存所需信息。

## 1. 更深却连训练集都学不好

如果深网络只是过拟合，通常训练误差更低而验证误差变高。如果训练误差也比浅网络高，首先面对的是优化退化。理论上额外层若能精确实现恒等映射，深模型至少可以复用浅模型的解；实际参数化、初始化和优化未必容易找到它。

残差连接把“造一辆新车”改成“在原车上调整零件”：目标 $H(x)$ 写为 $x+F(x)$，于是无需变化时只需学习 $F\approx0$。比喻的边界是：网络仍可能产生很大的 F，恒等路径也不保证任何输入都稳定。

## 2. 演进不是年代清单，而是瓶颈清单

| 架构 | 核心结构与所解问题 | 新代价或局限 | 使用时先检查 |
| :--- | :--- | :--- | :--- |
| LeNet-5 | 卷积、下采样、分类头组成端到端系统 | 容量与数据规模有限 | 输入尺寸、通道、任务 |
| AlexNet | ReLU、Dropout、GPU 训练推动更大 CNN | 大分类头与计算成本 | 预处理及训练条件 |
| VGG | 连续 3×3 与分辨率金字塔，模块规则 | 经典分类头参数庞大 | 是否保留全连接头 |
| Inception | 多尺度并行、1×1 降维、GAP | 分支设计复杂 | 每分支空间尺寸与通道 |
| ResNet | 恒等或投影捷径，学习残差 | 加法要求张量同形 | stride、通道、激活位置 |
| DenseNet | 拼接所有前层特征，复用信息 | 通道增长与激活存储 | growth rate、压缩与内存 |
| MobileNetV1/V2 | 可分离卷积、倒残差、线性瓶颈 | 实测速度受硬件制约 | 通道对齐、延迟与精度 |
| ConvNeXt | 大核 depthwise、现代化训练与块设计 | 大核成本与配方耦合 | 训练配方是否公平 |

VGG-16 的经典三层全连接头参数约 123.64M，模型约 138.36M，约占 89%；换成 GAP 后这一比例就不成立。不要把“全连接占比高”归为所有 VGG 风格网络的固有事实。Inception 的多分支提供不同尺度，1×1 先减通道再做昂贵空间卷积，最后沿通道拼接；GAP 把空间平均成通道描述，不承担高分辨率恢复。

```mermaid
flowchart LR
  L["LeNet：端到端卷积"] --> A["AlexNet：激活与规模"]
  A --> V["VGG：规则小核堆叠"]
  V --> I["Inception：多尺度与瓶颈"]
  I --> R["ResNet：恒等捷径"]
  R --> D["DenseNet：密集特征拼接"]
  R --> M["MobileNet：轻量与倒残差"]
  M --> C["ConvNeXt：现代卷积设计"]
```

## 3. ResNet 的加法捷径如何传递梯度

令 $x,F(x),y\in\mathbb R^d$，$y=x+F(x)$，则微分为 $dy=(I+J_F)dx$。上游列梯度 g 给

$$
\nabla_xL=(I+J_F)^Tg=g+J_F^Tg.
$$

第一项是直连贡献，不必经过分支内所有权重。它提供一条更短的路径，但两项仍可能抵消；不能把“高速公路”理解成整体梯度永不衰减的证明。原始 Post-Activation 块在相加后还接 ReLU，梯度再乘输出掩码。Pre-Activation 块把归一化与激活放到分支前方，在满足对应结构条件时让捷径更直接。

### 3.1 BasicBlock、Bottleneck 与投影

BasicBlock 通常有两个 3×3。Bottleneck 用 1×1 降维、3×3 空间处理、1×1 升维，外部通道可为内部的 4 倍。若输入为 `(B,64,32,32)`，主分支输出 `(B,128,16,16)`，原输入无法直接相加，需要捷径 1×1、stride=2 投影到同形。投影捷径的 Jacobian 是 $J_P$ 而不是恒等 I，不能套用无条件的“+1”。

手算外宽 256、内宽 64，均忽略偏置与 BN：一个 256→256 的 3×3 参数为 $256×256×9=589824$。瓶颈三层分别为 $256×64=16384$、$64×64×9=36864$、$64×256=16384$，总和 69632。比值 $69632/589824=0.118056$，约少 8.47 倍。这比较的是一个三层瓶颈与一个单 3×3，二者深度与函数类不同，不能据此宣称精度相同；若另需投影，成本还要加上它。

### 3.2 Add 与 Concat 保存信息的方式不同

ResNet 的 Add 保持通道数，强制两分支对齐到相同坐标系。DenseNet 用 $h_l=F_l([h_0,h_1,\ldots,h_{l-1}])$，方括号表示通道拼接，旧特征显式保留，通道数随增长率增加。Concat 不要求两支通道相同，但要求 batch 和空间大小一致。

MobileNetV2 的倒残差先把窄通道扩展到宽空间，用 depthwise 做空间处理，再线性投影回窄通道。窄瓶颈末尾不加 ReLU，是为了减少在低维表示中硬裁剪造成的信息损失；这不意味着整个块没有非线性。只有 stride=1 且输入输出通道一致时才直接做恒等相加。

### 3.3 SE 与 CBAM 插件

SE 先 GAP 得 `(B,C)`，经降维、激活、升维和 Sigmoid 得通道权重 `(B,C)`，再广播为 `(B,C,1,1)` 与输入相乘。若缩减比 r，无偏置两层参数约 $2C^2/r$。例如 C=64、r=16，中间宽 4，参数 $64×4+4×64=512$。

CBAM 进一步使用通道聚合的平均/最大图构造空间权重 `(B,1,H,W)`，依次调节通道和位置。注意力权重是模型内部的调节信号，不自动等于可信解释；接入插件后仍需看额外时延、参数与受控消融。

## 4. U-Net：分类愿意丢掉的信息，恢复任务却需要

分类只需知道“是什么”，GAP 能压缩空间；分割、去噪、超分与融合还需知道“精确在哪里、像素应该是多少”。下采样提取上下文的同时丢失相位与细节，单靠上采样无法恢复所有内容。U-Net 将编码器同尺度的高分辨率特征直接拼到解码器：语义来自深层，细节来自浅层。

三次下采样的例子：输入 `(B,3,128,128)` 经通道 16、32、64 的编码块，空间分别为 128、64、32；瓶颈为 `(B,128,16,16)`。上采样至 32 与 64 通道 skip 拼接得到 192 通道，再卷积到 64；随后 64+32=96 通道卷积到 32；最后 32+16=48 卷积到 16，1×1 输出 3 通道。

```mermaid
flowchart TD
  X["输入 B,3,128,128"] --> E1["编码 E1：16,128,128"]
  E1 --> E2["编码 E2：32,64,64"] --> E3["编码 E3：64,32,32"]
  E3 --> B["瓶颈：128,16,16"]
  B --> D3["上采样 + E3 拼接：192 通道；卷积到 64"]
  E3 --> D3
  D3 --> D2["上采样 + E2 拼接：96 通道；卷积到 32"]
  E2 --> D2
  D2 --> D1["上采样 + E1 拼接：48 通道；卷积到 16"]
  E1 --> D1
  D1 --> Y["1×1 输出 B,3,128,128"]
  R["残差瓶颈 256→64→64→256"] --> ADD["与输入逐元素相加"]
  S["同形输入捷径"] --> ADD
```

Residual U-Net 在块内部引入加法，Attention U-Net 对 skip 做门控；扩散 U-Net 再接时间步与条件信息，并可能在部分尺度使用注意力。U 形结构多尺度兼顾局部和全局，适合逐像素预测，但不是所有扩散系统唯一可用的骨干。

## 5. 从零实现并核对形状

### 5.1 CIFAR 风格 ResNet-18

保留 `[2,2,2,2]` 个 BasicBlock 与投影逻辑，首层改为适合 32×32 的 3×3、stride=1；这与 ImageNet 标准 stem 不同。合成输入只验证前后向，不报告分类性能。

```python
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
torch.manual_seed(7)

class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.shortcut = (nn.Identity() if cin == cout and stride == 1 else
                         nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                                       nn.BatchNorm2d(cout)))
    def forward(self, x):
        a, b = self.branch(x), self.shortcut(x)
        assert a.shape == b.shape
        return torch.relu(a + b)

class ResNet18(nn.Module):
    def __init__(self, classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(64), nn.ReLU())
        cin, stages = 64, []
        for i, cout in enumerate([64, 128, 256, 512]):
            stages.append(nn.Sequential(BasicBlock(cin, cout, 1 if i == 0 else 2),
                                         BasicBlock(cout, cout)))
            cin = cout
        self.stages = nn.ModuleList(stages)
        self.head = nn.Linear(512, classes)
    def forward(self, x):
        x = self.stem(x)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            print('stage', i + 1, tuple(x.shape))
        return self.head(x.mean((2, 3)))

net = ResNet18()
z = net(torch.randn(2, 3, 32, 32))
nn.functional.cross_entropy(z, torch.tensor([1, 2])).backward()
assert z.shape == (2, 10)
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
```

### 5.2 三下三上的 Mini-UNet

本实现使用同尺寸卷积和插值到 skip 的精确大小，支持奇数宽高。原始 U-Net 的 valid 卷积与裁剪策略不同，不要混用尺寸推导。

```python
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)

def double_conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())

class MiniUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3 = double_conv(3, 16), double_conv(16, 32), double_conv(32, 64)
        self.mid = double_conv(64, 128)
        self.d3, self.d2, self.d1 = double_conv(192, 64), double_conv(96, 32), double_conv(48, 16)
        self.out = nn.Conv2d(16, 3, 1)
    def fuse(self, x, skip, block):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        print('concat', tuple(x.shape))
        return block(x)
    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        mid = self.mid(F.max_pool2d(e3, 2))
        print('encoder', e1.shape, e2.shape, e3.shape, 'mid', mid.shape)
        d3 = self.fuse(mid, e3, self.d3)
        d2 = self.fuse(d3, e2, self.d2)
        return self.out(self.fuse(d2, e1, self.d1))

net = MiniUNet()
for size in [128, 127]:
    x = torch.randn(2, 3, size, size)
    net.zero_grad(set_to_none=True)
    y = net(x)
    assert y.shape == x.shape
    (y - x).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
```

## 6. 结构迁移时怎样审计每一次信息丢失

### 6.1 分类头和恢复头的形状契约

ResNet 的最后特征若是 `(B,512,4,4)`，GAP 把每个通道16个数求平均，得到 `(B,512)`。10类线性头有 $512×10+10=5130$ 参数；若直接展平接同一分类头，则有 $8192×10+10=81930$ 参数。GAP 减少参数并施加空间聚合先验，但两个不同布局若通道均值相同，分类头就无法区分。对于需要精确定位的分割和恢复，这种信息压缩通常不能直接放在唯一输出路径上。

Mini-UNet 的最后1×1卷积从16通道到3通道，有 $16×3+3=51$ 参数，应用在每个位置，不会把128×128压成一个向量。做分割时可换成 K 个类别 logits，并对每个像素计算 CE；做连续重建时通常输出与目标同形的实数，用适合任务的回归损失。两个输出头都使用卷积，却有不同的概率解释与标签 dtype。

### 6.2 Skip 不会自动恢复所有丢失细节

浅层特征本身可能已经经过步长卷积、非线性裁剪或有损预处理。即使把它们直接传给解码器，也不代表保留了原始图像的所有信息。编码器分支和解码器上采样需对齐到相同物理位置；超分里的尺度、融合里的配准误差、分割里的标签插值方式都会影响结果。分类标签不受某些平移影响，并不意味着逐像素标签也能独立随机平移。

恢复实验可以先测试恒等输入：关闭噪声或退化，检查网络是否能拟合少量图像的原样输出；再引入一种可控退化。若第一步都失败，直接增加复杂注意力模块没有解决诊断问题。对残差输出 $\hat y=x+F(x)$，还要确认输入与目标分辨率、通道和归一化尺度相同，否则捷径本身就没有定义。

### 6.3 公平比较骨干

参数相同不等于训练预算相同，MACs 相同也不等于实测延迟相同。比较至少记录输入分辨率、优化器、训练步数、增强、预训练来源、参数量、峰值内存与目标设备时延。若一个模型使用更强预训练而另一个从零训练，结论应写成“该完整方案更好”，不能直接归因于某个块结构。

冻结预训练骨干时还要区分参数梯度和模块状态：把参数设为不求导，并不会自动阻止BN在train模式更新运行统计。若目标是固定特征提取器，除了冻结权重，还应明确骨干的train/eval行为，并记录分类头是否仍在训练。这样才能把迁移收益与统计漂移分开解释。

## 7. 避坑专栏

1. Add 保持通道数、Concat 增加通道数，解码器卷积输入通道必须相应改变。
2. 奇数图像反复池化会取整，简单乘 2 上采样未必匹配 skip；精确指定目标大小或定义一致裁剪规则。
3. 预训练权重绑定输入通道、归一化与任务分布；加载成功不代表预处理正确。
4. 相加后的 ReLU 与预激活块有不同梯度路径，不能只改一行位置便宣称复现某架构。
5. 重建网络输出通常保留连续值，最终 Sigmoid 是否合理由目标范围决定，不能照搬分类概率头。
6. 检验 skip 的空间对齐，尤其配准、超分和融合任务；尺寸相同仍可能相位偏移。

## 8. 六道自测与答案

1. **问：深网训练误差更高能直接叫过拟合吗？** 答：不能。先考虑优化退化、初始化或管线问题，过拟合主要描述训练与泛化差距。
2. **问：投影捷径可以不带 stride 吗？** 答：若主分支缩小空间，捷径也须缩小到同形，否则无法逐元素相加。
3. **问：瓶颈本例总参数？** 答：16384+36864+16384=69632，不含 BN、bias 与额外投影。
4. **问：U-Net 拼接 128 与 64 通道后多少？** 答：192 通道，空间必须相同；不是相加后的 128 或 64。
5. **问：MobileNetV2 为什么先升维？** 答：让空间处理与非线性在较宽表示中进行，最后线性压缩回窄瓶颈，减少低维硬截断的信息损失。
6. **问：有 SE 是否证明通道权重可解释？** 答：不。它证明模型使用可学习门控，权重与人类语义的对应需要额外干预或验证。
