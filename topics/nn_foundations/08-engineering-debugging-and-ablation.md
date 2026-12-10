# 08 工程、调试与消融：让训练结果能被解释和复现

> [导航](README.md) · [上一章](07-sequence-rnn-attention-and-transformer.md) · [下一章](09-cheatsheet-formulas-and-interview-qa.md)。本章属于工程闭环支柱：从“程序能跑”走向“结果可信、错误可定位、状态可恢复”。

## 1. 风扇在转，目标却可能已经错了

静默 Bug 像仪表正常但接错管道的工厂：训练损失下降，标签却与图像错位；指标提升，预处理却泄漏了验证统计。报错容易被注意，缓慢而合理的错误最耗算力。调试应像标准体检：先核对输入，再检查基础指标，然后逐项干预。

### 1.1 数据与加载器

Dataset 的 `__getitem__` 应返回语义明确的数据和标签；DataLoader 负责组批、洗牌与进程加载。`num_workers` 不是越大越快，需按存储、CPU、样本解码成本实测。GPU 传输可配 `pin_memory=True` 与 `non_blocking=True`，CPU 任务则不一定获益。`persistent_workers=True` 要求 workers>0，并且 worker 内部的随机状态和缓存需要管理。

变长序列用 `collate_fn` 填充并产生有效长度或 mask，填充值不能成为可预测标签的捷径。所有标准化参数只从训练集拟合；划分应先于有数据依赖的特征选择、标准化与采样。来自同一患者、场景、时间段的相关样本还需按组划分，随机逐条切分可能泄漏。

## 2. 七步调试法与可证伪检查

1. **先看数据。** 可视化若干输入、标签与增强后样本，打印范围、dtype、形状、NaN/Inf；随机挑一个索引人工追踪到原始来源。
2. **跑最简基线。** 先证明指标管线正确。分类可比较多数类或线性模型，恢复可比较恒等、插值或简单滤波，避免复杂模型掩盖目标错误。
3. **核验初始损失。** 均匀 K 类 CE 为 $\ln K$，10 类为 2.302585；随机非零 logits、类别权重和 reduction 会改变数值，不要求机械相等。
4. **单 batch 过拟合。** 关闭增强和正则，用固定少量样本检查能否充分拟合。失败先查梯度和标签，也考虑容量、矛盾标签与优化预算，不能据此断言“99% 一定是代码错”。
5. **看健康指标。** 记录逐层激活、梯度、参数更新/参数范数。$\|\Delta W\|/(\|W\|+\epsilon)$ 是诊断量，没有适合所有参数的固定健康常数，偏置与归一化尺度尤其不同。
6. **容量与正则分开。** 先证明模型能拟合，再用验证控制过拟合；若从一开始把多种强正则叠满，很难判断模型是否有能力完成任务。
7. **保存可复现实验记录。** 配置、代码版本、数据版本、种子、日志和 checkpoint 一起保存；TensorBoard 或 WandB 是查看工具，不能替代记录完整性。

```mermaid
flowchart TD
  A["数据、标签、划分检查"] --> B["最简基线与初始损失"]
  B --> C["单 batch 可拟合吗"]
  C --> D["否：查梯度、目标、容量与预算"]
  C --> E["是：完整训练集与验证"]
  E --> F["多种子受控消融"]
  D --> C
```

## 3. 显存手算与精度选择

### 3.1 100M 参数的账本

FP32 参数每个 4 字节，梯度 4 字节，AdamW 一阶与二阶状态共 8 字节。100000000 个参数仅这些长期张量即为 $100000000×16=1600000000$ 字节，即 1.6 GB，换成 GiB 是 $1.6×10^9/2^{30}=1.490116$ GiB。

再假设缓存 40 个 `(8,256,64,64)` FP32 激活，每个 $8×256×64×64×4=33554432$ 字节=32 MiB，总 1280 MiB=1.25 GiB。只是这些激活加参数状态就约 2.74 GiB；真实网络可能保存更多张量、注意力矩阵和算子工作区，因此峰值可能远高。不能从 100M 参数数目直接推出一定要 10 GB。

`memory_allocated` 是活跃张量，`memory_reserved` 是分配器保留内存；缓存与仍被引用的张量不是一回事。`empty_cache` 不能释放仍在计算图里使用的张量。

### 3.2 AMP、累积与裁剪

| 精度 | 关键性质 | 训练策略 |
| :--- | :--- | :--- |
| FP32 | 数值范围与有效精度较充足 | 基线与敏感归约 |
| FP16 | 指数范围小，细梯度可下溢 | autocast 配 GradScaler |
| BF16 | 指数位数与 FP32 相同，有效精度较低 | 支持硬件上常无需 scaling，仍检查有限性 |

AMP 让不同算子选择适合精度，不是把所有张量统一 `.half()`。FP16 scaling 先把 loss 放大，再反向；裁剪前必须 unscale，否则剪的是人为放大的梯度。相关接口与行为见 [PyTorch AMP 文档](https://docs.pytorch.org/docs/2.15/amp.html)。

梯度累积若每微批相同大小，把均值 loss 除以累积次数即可。最后不足一组时应除实际微批数；若微批大小不同，应按样本数权重归一化。本章模板直接对整组样本总数归一化。BN 仍只看单个微批，不能模拟真正的大 batch 统计。

```mermaid
flowchart TD
  O["OOM"] --> A["1 检查带图日志与不必要引用"]
  A --> B["2 减 micro-batch，梯度累积"]
  B --> C["3 适当使用 AMP"]
  C --> D["4 激活重计算 checkpointing"]
  D --> E["5 调整分辨率、序列长度或模型结构"]
```

## 4. 完整训练脚手架

保存为 `train_template.py`。默认 CPU 可跑；`--overfit-one-batch` 固定一批数据；`--resume last.pt` 恢复本脚本自己生成且可信的 checkpoint。模板每 epoch 保存 last 和最佳 best，支持随机状态恢复。示例使用无随机增强、num_workers=0；多进程预取、分布式和任意外部数据源的精确续训还需额外记录采样进度。

```python
import argparse
import itertools
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--accum-steps', type=int, default=3)
    ap.add_argument('--overfit-one-batch', action='store_true')
    ap.add_argument('--resume', default='')
    args = ap.parse_args()
    if args.epochs < 1 or args.accum_steps < 1:
        raise ValueError('epochs 与 accum-steps 必须为正')
    seed_all(7)
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.randn(512, 20)
    teacher = torch.randn(20, 3)
    y = (x @ teacher).argmax(1)
    train_ds, val_ds = TensorDataset(x[:384], y[:384]), TensorDataset(x[384:], y[384:])
    if args.overfit_one_batch:
        train_ds = TensorDataset(x[:32], y[:32])
    gen = torch.Generator().manual_seed(19)
    loader = DataLoader(train_ds, batch_size=32, shuffle=True, generator=gen,
                        num_workers=0, pin_memory=device.type == 'cuda')
    valid = DataLoader(val_ds, batch_size=64, num_workers=0)
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01,
                            weight_decay=0 if args.overfit_one_batch else 0.01)
    updates_per_epoch = math.ceil(len(loader) / args.accum_steps)
    total = args.epochs * updates_per_epoch
    warm = max(1, total // 10)
    def factor(step):
        if step < warm:
            return (step + 1) / warm
        progress = min(1., (step - warm) / max(1, total - warm))
        return 0.5 * (1 + math.cos(math.pi * progress))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    start, best = 0, float('inf')
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=False)
        # 日程长度影响 LambdaLR 的函数，恢复时保持原预算。
        if ck['config']['epochs'] != args.epochs:
            raise ValueError('恢复时 epochs 须与原日程一致')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        start, best = ck['epoch'] + 1, ck['best_metric']
        random.setstate(ck['python_rng'])
        np.random.set_state(ck['numpy_rng'])
        torch.set_rng_state(ck['torch_rng'])
        gen.set_state(ck['loader_rng'])
        if use_amp and ck['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
    Path('config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    for epoch in range(start, args.epochs):
        model.train()
        iterator, loss_sum, seen = iter(loader), 0., 0
        while True:
            group = list(itertools.islice(iterator, args.accum_steps))
            if not group:
                break
            denom = sum(len(yb) for _, yb in group)
            opt.zero_grad(set_to_none=True)
            for xb, yb in group:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    loss = nn.functional.cross_entropy(model(xb), yb, reduction='sum')
                scaler.scale(loss / denom).backward()
                loss_sum += loss.item()
                seen += len(yb)
            scaler.unscale_(opt)
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()
        model.eval()
        val_sum, count = 0., 0
        with torch.no_grad():
            for xb, yb in valid:
                xb, yb = xb.to(device), yb.to(device)
                val_sum += nn.functional.cross_entropy(model(xb), yb, reduction='sum').item()
                count += len(yb)
        metric = val_sum / count
        improved = metric < best
        best = min(best, metric)
        checkpoint = dict(model=model.state_dict(), optimizer=opt.state_dict(),
                          scheduler=sched.state_dict(), scaler=scaler.state_dict(),
                          epoch=epoch, best_metric=best, config=vars(args),
                          python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                          torch_rng=torch.get_rng_state(), loader_rng=gen.get_state(),
                          cuda_rng=torch.cuda.get_rng_state_all() if use_amp else None)
        torch.save(checkpoint, 'last.pt')
        if improved:
            torch.save(checkpoint, 'best.pt')
        print(epoch, 'train', loss_sum / seen, 'val', metric,
              'grad_norm_before_clip', float(norm), 'lr', opt.param_groups[0]['lr'])

if __name__ == '__main__':
    main()
```

若启用严格确定性，可另设置 `torch.use_deterministic_algorithms(True)` 并处理不支持算子的显式错误。固定种子不保证跨不同硬件、库版本与并行配置逐位一致；报告环境版本与允许的数值容差。

## 5. 消融表如何支持结论

先冻结数据划分、预处理、指标、训练预算与选模型规则。要证明 A、B 独立贡献，至少比较 baseline、A、B、A+B；只看逐步叠加表不能分离交互作用。每组运行相同多个种子，报告每次结果与均值±样本标准差，配对比较同种子差值。

| 组 | A | B | 预算 | 需要记录的量 |
| :--- | :--- | :--- | :--- | :--- |
| Baseline | 关 | 关 | 固定更新步数 | 质量指标、参数、MACs、时延、显存 |
| A | 开 | 关 | 相同 | 同上，并列出实际种子 |
| B | 关 | 开 | 相同 | 同上，保持选模规则 |
| A+B | 开 | 开 | 相同 | 同上，检查是否有交互 |

例如三个配对差值为 `(0.2,-0.1,0.3)`，均值 0.133333，样本标准差 $\sqrt{[(0.066667)^2+(-0.233333)^2+(0.166667)^2]/2}=0.208167$。这是教学数字，不是任何模型的实测结果；少量种子的波动提示不要仅凭最高一次就宣布普遍提升。

## 6. 避坑专栏

1. `loss_sum += loss` 保留图，日志用标量 item；预测缓存用脱图结果。
2. train/eval 与梯度开关独立，验证同时管理两者。
3. 梯度累积尾组不能仍除完整累积次数，模板按实际样本数处理。
4. FP16 裁剪前 unscale，遇非有限值先定位来源，不用无限减小学习率掩盖数据错误。
5. checkpoint 只有权重无法完整续训，优化器、调度器、scaler 和随机状态同样重要。
6. 反复在测试集选超参数会污染最终评价，多种子也不能补救这种泄漏。

## 7. 六道自测与答案

1. **问：100M 参数 FP32 AdamW 基础显存？** 答：16 字节/参数，共 1.6 GB=约 1.49 GiB，不含激活和工作区。
2. **问：微批大小 8、8、4 应如何归一化？** 答：三个损失都用 sum，然后各除总样本 20，再累积；若分别均值再简单除 3，小微批会被过度加权。
3. **问：BN 在累积中等效 20 样本 batch 吗？** 答：不。前向统计分别来自 8、8、4 个样本，梯度汇总不能倒过来改变它们。
4. **问：单 batch 失败下一步？** 答：查数据和冲突标签、输出目标与 dtype、梯度连通、步长、容量和预算，逐项构造可验证假设。
5. **问：最佳验证模型等于最后模型吗？** 答：不一定。保存 best 与 last 分别服务最终选模与续训。
6. **问：A+B 优于 baseline 能证明 A 有效吗？** 答：不能单独证明，需要 A 与 baseline、A+B 与 B 等对照，还要看噪声与交互。
