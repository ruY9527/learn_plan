# 03 后训练：示范、偏好与可验证奖励分别教什么

> [导航](README.md) · [上一章](02-pretraining-scaling-laws-and-long-context.md) · [下一章](04-lora-qlora-and-peft-deep-dive.md)。训练支柱：从续写分布适应助手任务，不把一种目标当作所有能力提升的来源。

## 1. 岗前示范、两份作业与自动判题器

预训练像广泛阅读，SFT像看合格员工怎样完成任务，偏好优化像比较两份作业，可验证奖励像运行测试。类比边界是：模型并不因此获得完美事实或正确价值判断；训练信号只覆盖数据、偏好和验收器实际定义的部分。

```mermaid
flowchart LR
  P["预训练：预测文本"] --> S["SFT：示范任务行为"]
  S --> D["DPO：离线偏好对"]
  S --> R["PPO/GRPO：采样、奖励与策略更新"]
  D --> E["任务、通用、格式与安全验收"]
  R --> E
```

## 2. SFT：只在指定目标位置算损失

| 方法 | 教师信号 | 优化对象 | 额外角色与主要成本 | 适用问题 |
| :--- | :--- | :--- | :--- | :--- |
| SFT | 一份合格示范 | 有效目标Token的负对数似然 | 示范清洗与模板校验 | 学会任务格式、行为与基础能力 |
| PPO式RLHF | 采样回答的奖励 | 带比例裁剪与约束的策略目标 | 参考、奖励、价值估计与在线采样 | 奖励可学习而难写规则的任务 |
| DPO | chosen/rejected偏好对 | 相对参考策略的成对分类loss | 参考分数与离线偏好数据 | 已有可靠偏好对的行为调整 |
| GRPO | 同一问题一组回答的奖励 | 组内相对优势加权的策略目标 | 无Critic，仍有采样、奖励与参考成本 | 数学/代码等可验证任务或其他可靠奖励 |

因果LM用位置t的logits预测t+1标签。Completion-only把system/user及非目标部分labels设为-100，CE的ignore_index跳过它们；assistant输入仍参与计算图，作为条件影响后续预测。“不对Prompt算loss”不等于模型不读取Prompt。

给序列`[BOS,user,Q,assistant,A,EOS]`，若assistant角色起点属于模板条件，监督可只覆盖A与EOS；具体边界由训练模板定义。padding按attention_mask和真实长度屏蔽，若pad与EOS共用ID，不能按ID一刀切删掉真实句末EOS标签。

### 2.1 Packing要同时定义注意力与标签边界

把多个短样本拼满窗口可降低padding浪费。若不希望样本互相可见，需要块对角因果mask，并相应重置位置或使用支持varlen边界的实现；普通拼接后仅加EOS不会自动形成隔离。也有训练方案允许跨样本可见，必须明确这是所选目标而非误认为已经隔离。

报告loss按有效监督Token汇总，不按包含大量masked token的总长度平均。多设备或梯度累积时，不同微批有效Token数可能不同，简单平均各微批均值会改变权重；应按实际目标Token归一化。

若m_t表示位置t是否为监督目标，精确口径是$L_{SFT}=-\sum_t m_t\log p_\theta(x_t\mid x_{<t})/\sum_t m_t$。例如两批分别有1与3个有效Token、批均值loss为2与4，合并loss应为(1×2+3×4)/4=3.5，直接平均两个均值却得到3。这里的m是标签位置的mask，代码移位后logits[:,t-1]才对应labels[:,t]。

## 3. RLHF/PPO：四个角色与一个奖励边界

Policy产生回答，Reference限制偏离，Reward Model给偏好分，Critic估计价值以降低优势估计方差。这是常见四角色图，不保证四份完整模型始终同驻GPU；共享、offload、流水线和模型大小会改变内存。KL惩罚鼓励策略别离参考太远，但不能保证不会奖励黑客。

Bradley-Terry模型假设偏好概率$P(y_w\succ y_l|x)=\sigma(r(x,y_w)-r(x,y_l))$。奖励模型用人类或其他可信偏好对学习排序；偏好数据带偏见、长度偏好或事实错误时，这些问题可能被放大。PPO还涉及在线采样、旧策略比例、裁剪和价值拟合，工程状态多。

## 4. DPO：把隐式奖励差转成二分类损失

考虑带参考KL的奖励最大化，一类最优策略满足$\pi^*(y|x)\propto\pi_{ref}(y|x)e^{r(x,y)/\beta}$。取对数并整理：

先固定x，把有限回答集合上的目标写为$\sum_y\pi_y r_y-\beta\sum_y\pi_y\log(\pi_y/\pi_{ref,y})$，加约束$\lambda(\sum_y\pi_y-1)$。对π_y求导得$r_y-\beta[\log(\pi_y/\pi_{ref,y})+1]+\lambda=0$。因此$\log(\pi_y/\pi_{ref,y})=r_y/\beta+\lambda/\beta-1$；后两项与y无关，归一化后成为- log Z(x)。这就是下面隐式奖励关系的来源，前提包括参考概率在所需支持集上为正。

$$
r(x,y)=\beta\log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)}+\beta\log Z(x).
$$

同一问题两回答的奖励相减时Z项消去。把策略参数化为πθ并代入偏好概率，得到[DPO](https://arxiv.org/abs/2305.18290)目标：

$$
z=\beta[(\log\pi_\theta(y_w|x)-\log\pi_{ref}(y_w|x))
-(\log\pi_\theta(y_l|x)-\log\pi_{ref}(y_l|x))],\quad L=-\log\sigma(z).
$$

回答概率通常是completion有效Token的对数概率求和，不能把长度归一化悄悄混入另一种目标。Reference冻结不反传；实现可缓存参考分数，但需绑定准确模型、模板与数据版本。

### 4.1 数值与梯度零跳步

取logπθ(w)=-2、logπref(w)=-3、logπθ(l)=-3、logπref(l)=-2，β=0.1。两相对改变量为1与-1，隐式奖励差z=0.1×2=0.2。σ(0.2)=0.549833997，loss=0.598138869。

$dL/dz=\sigma(z)-1=-0.450166003$，对chosen对数概率梯度为-0.0450166003，对rejected为+0.0450166003。梯度下降提高chosen相对分数、降低rejected。若z很负，错误偏好样本的系数绝对值更大；β还同时控制尺度，不能笼统说“β越小一定越易崩坏”或“越大越安全”。

## 5. GRPO与RLVR：组内比较替代价值模型

对同一个问题采G个回答，奖励r_i，组均值μ、总体标准差σ，优势$A_i=(r_i-\mu)/(\sigma+\epsilon)$。奖励[1,0,1,0]时μ=0.5，方差0.25，σ=0.5，忽略极小epsilon得到[1,-1,1,-1]。若torch.std用样本修正，会得到不同数字，必须显式correction=0。

GRPO用这些优势参与策略比例与裁剪目标，并可加参考KL。示意token目标为min(ρA,clip(ρ,1-ε,1+ε)A)，ρ是当前/旧策略概率比；无Critic不等于没有Reference、采样策略或奖励系统。具体长度归一化、KL位置和裁剪细节在不同实现中可能变化。

```mermaid
flowchart TD
  P["PPO：Policy、Reference、Reward、Critic"] --> C["优势来自价值估计等信号"]
  D["DPO：Policy与冻结Reference"] --> O["离线chosen/rejected分类目标"]
  G["GRPO：同问题一组回答"] --> R["奖励均值/标准差→相对优势"] --> U["策略比例、裁剪与可选KL"]
```

RLVR用可验证结果如数学答案、代码测试给奖励；GRPO可使用这种奖励，但两者不是同义词。[DeepSeekMath](https://arxiv.org/abs/2402.03300)提出GRPO作为PPO变体。其他商业模型的内部训练不能仅凭输出风格推断。增加测试时采样/搜索预算可能改善结果，也可能增加错误路径，必须用质量—成本曲线评估。

全组奖励相同会使中心化优势近零，没有相对学习信号；判题器不完整时模型可能钻测试空子。格式奖励不能替代正确性，长答案也不自动代表高质量推理。需要独立测试、反作弊与分布外评估。

### 5.1 一次裁剪到底阻止了什么

设ε=0.2。对优势A=1、概率比ρ=1.5，未裁剪项1.5，裁剪项1.2，取min后为1.2，限制过度提高已获正优势动作的收益。对A=-1、ρ=0.5，两个项为-0.5与-0.8，取min为-0.8，限制过度降低负优势动作概率的收益。训练一般最小化这个目标的负数。裁剪约束的是相对旧策略的更新激励，不等于全分布KL有硬上限。

## 6. 完整PyTorch核验

独立运行，演示监督mask、DPO梯度和GRPO优势。它没有实现完整PPO/GRPO训练器，明确只验证各核心目标，不把局部公式演示当大模型强化学习结果。

```python
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(7)

def completion_loss(logits, labels):
    # logits: B,T,V；位置t预测labels的t+1。
    targets=labels[:,1:]
    valid=(targets!=-100).sum()
    if valid==0:
        raise ValueError('该批没有有效监督Token')
    return F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),
                           targets.reshape(-1),ignore_index=-100,reduction='sum')/valid

ids=torch.tensor([[1,2,3,4,5,0],[1,2,3,6,7,5]])
attention_mask=torch.tensor([[1,1,1,1,1,0],[1,1,1,1,1,1]])
labels=ids.clone();labels[:,:3]=-100;labels[attention_mask==0]=-100
logits=torch.randn(2,6,8,requires_grad=True)
loss=completion_loss(logits,labels);loss.backward()
assert torch.equal(logits.grad[:,:2],torch.zeros_like(logits.grad[:,:2]))
assert torch.equal(logits.grad[0,4],torch.zeros_like(logits.grad[0,4]))
assert logits.grad[:,2:4].abs().sum()>0
print('labels',labels,'effective targets',(labels[:,1:]!=-100).sum().item(),'SFT loss',loss.item())

def dpo_loss(policy_w,policy_l,ref_w,ref_l,beta=.1):
    z=beta*((policy_w-ref_w)-(policy_l-ref_l))
    return -F.logsigmoid(z).mean()
pw=torch.tensor([-2.],dtype=torch.float64,requires_grad=True)
pl=torch.tensor([-3.],dtype=torch.float64,requires_grad=True)
rw,rl=torch.tensor([-3.],dtype=torch.float64),torch.tensor([-2.],dtype=torch.float64)
dpo=dpo_loss(pw,pl,rw,rl);dpo.backward()
assert abs(dpo.item()-.5981388693815918)<1e-12
assert pw.grad.item()<0 and pl.grad.item()>0
print('DPO',dpo.item(),'chosen/rejected gradients',pw.grad.item(),pl.grad.item())

def group_advantage(rewards,eps=1e-8):
    mean=rewards.mean(dim=-1,keepdim=True)
    std=rewards.std(dim=-1,correction=0,keepdim=True)
    return (rewards-mean)/(std+eps)
rewards=torch.tensor([[1.,0.,1.,0.],[1.,1.,1.,1.]])
adv=group_advantage(rewards)
torch.testing.assert_close(adv[0],torch.tensor([1.,-1.,1.,-1.]))
assert torch.equal(adv[1],torch.zeros(4))
print('GRPO advantage',adv)
```

## 7. 训练与数据的验收边界

SFT loss下降说明所监督分布拟合改善，不保证通用能力或事实性。偏好优化还需控制chosen/rejected来源、长度差和分布；在线奖励要记录判题器版本与失败案例。把评测题生成的答案回流训练后，原题就不能再作为独立验收。

跟踪有效Token、mask比例、参考分数、偏好margin、KL、奖励分布、全组同分率与任务成功率。只有一条总loss不足以定位：可能mask全错、奖励全同分、模型只学格式或判题器出漏洞。对每个关键指标准备小数值和单元断言，先验证代码再扩大算力。

## 8. 踩坑实录与六道自测

1. **忘记因果移位**：同位置logits对同位置输入算CE会改变任务。逐位写出位置t预测t+1，核对labels[:,1:]和logits[:,:-1]再看loss曲线。

2. **按EOS值删除所有标签**：真实EOS与padding共享ID时会失去停止监督。根据attention_mask或真实长度确定padding，保留有效回答结尾的EOS。

3. **Packing误认为天然隔离**：只插EOS没有自动阻断跨样本注意力。明确选择连续流训练还是块隔离，检查mask、位置和边界标签是否符合目标。

4. **DPO悄悄改长度口径**：回答log概率求和与均值对应不同长度偏好。策略和参考使用同模板、同completion mask与同口径，记录长度差并做切片评测。

5. **GRPO标准差与论文例题不同**：默认样本修正会改变G=4的数值。显式声明correction和epsilon，另测全组同分、极小方差与无有效奖励。

6. **验证器有漏洞仍持续加预算**：通过部分测试不等于语义完全正确。保留独立隐藏测试与反例，监控奖励升高但真实成功率下降的分歧。

1. **问：masked Prompt是否不影响输出？** 答：仍作为条件影响后续，只有对应目标位置不直接计CE。
2. **问：DPO的Z为何消失？** 答：同问题两回答奖励相减，公共归一化项抵消。
3. **问：本例DPO梯度方向？** 答：chosen负、rejected正，下降更新提高前者相对概率。
4. **问：[1,0,1,0]优势？** 答：总体std=0.5，得到±1；用样本std会改变数值。
5. **问：无Critic等于只需一个模型吗？** 答：不是，还可能有Reference、旧策略和奖励模型或验证器。
6. **问：RLVR保证不会奖励黑客？** 答：不，验证器覆盖和抗作弊仍需独立评测。
