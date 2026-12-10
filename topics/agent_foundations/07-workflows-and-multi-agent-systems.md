# 07 工作流与多智能体：先计算协作收益，再增加角色

> [导航](README.md) · [上一章](06-mcp-skills-and-sandbox-execution.md) · [下一章](08-agent-evals-observability-and-safety.md)。编排与治理支柱：并行、隔离、异构是理由，角色数量本身不是收益。

## 1. 修一个按钮，不需要五个部门轮流开会

单 Agent 像全栈开发者，小任务沟通成本低。多 Agent 像团队，独立调研可并行，但交接、合并和验收会增加开销。三个值得拆分的信号：子任务上下文很大且可隔离；多个任务真正独立可并行；角色需要不同模型或权限。若所有人都读同一材料、写同一文件、依赖同一个结论，拆分可能更慢。

## 2. 五种工作流与三种拓扑

| 工作流 | 数据与控制流 | 收益 | 代价与适用边界 |
| :--- | :--- | :--- | :--- |
| Prompt Chaining | 固定阶段，中间 gate | 易测试，步骤清楚 | 前序错误需被 gate 截住 |
| Routing | 分类后选专属流程 | 降低单提示复杂度 | 路由错会让后续全部偏离 |
| Parallelization | sectioning 拆独立部分，voting 多候选 | 缩短独立工作的墙钟时间 | 总 Token 不一定减少，投票错误可能相关 |
| Orchestrator-Workers | 总控动态拆分并验收 | 适合未知子任务数量 | 分工、失败恢复和聚合更复杂 |
| Evaluator-Optimizer | 生成与评价有限迭代 | 适合有明确 rubric 的改进 | 评价器偏差与无休止修订 |

这些模式来自 [Building effective agents](https://www.anthropic.com/research/building-effective-agents) 的工程组织视角；其中哪些路由和拆分交由模型控制，决定系统自治程度，不能把所有模式都叫严格确定性的执行。

```mermaid
flowchart LR
  A["Chaining：A→Gate→B"] --> X["按依赖选择"]
  B["Routing：入口→专用分支"] --> X
  C["Parallel：独立扇出→聚合"] --> X
  D["Orchestrator：动态任务→Workers"] --> X
  E["Evaluator：生成→校验→有限修正"] --> X
```

Supervisor 掌握全局状态，子 Agent 只返回契约；Handoff 把控制权交给另一个角色，必须明确当前 owner、接收条件与返回边界；Swarm/Blackboard 让多个参与者共享任务板，需冲突检测、领取租约与合并者。它们是设计族，不是产品名称必须遵循的唯一实现。

```mermaid
flowchart TD
  S["Supervisor"] --> W1["私有上下文 Worker 1"]
  S --> W2["私有上下文 Worker 2"]
  H1["Handoff：售前 owner"] --> H2["支持 owner"] --> H3["退款 owner"]
  B["共享任务板：版本与租约"] --> A["成员 A 私有副本"]
  B --> C["成员 B 私有副本"]
  A --> B
  C --> B
```

## 3. 三 Worker 仓库复现调研轨迹与账本

教学任务：为一个有论文、源码和配置的 fixture 仓库写复现报告。总控先固定问题与证据格式；阅读员核对论文目标，架构员查模块接口，配置核查员查数据、种子和训练入口。三者仅写各自工作目录，返回 `task_id/claims/evidence/open_questions/artifact/usage`。

| 阶段 | 控制与结果 | 状态 |
| :--- | :--- | :--- |
| 0 | 总控创建 paper、code、config 三任务 | owner 与依赖明确 |
| 1 | 三者各读自己的材料，不读其他 Worker 私有消息 | 三个任务 running |
| 2 | 阅读员返回论文约束；架构员返回接口；配置员发现缺数据版本 | 两项 done，一项带缺口 |
| 3 | 总控逐条核查 evidence 路径与版本，禁止把缺口写成已复现 | 进入汇总 |
| 4 | Evaluator 检查论断是否都有来源、运行条件是否齐全 | 不齐项保留 open |
| 5 | 交付可复现步骤与未验证项，不宣称已经训练成功 | 明确完成范围 |

```json
{"task_id":"config","claims":[{"text":"数据版本尚未记录","evidence":"config/train.json#dataset_version"}],"open_questions":["需要数据快照标识"],"artifact":"workers/config/report.json","usage":{"input_tokens":20000,"output_tokens":500}}
```

预算假设：规划输入1000/输出200；三 Worker 各输入20000/输出500；汇总输入2000/输出800。总输入63000、输出2500，总量65500。500 字并不等于500 Token，上述500明确是 Token 预算，不能混用单位。

主控若五轮反复重读 60000 Token 原文，光原文输入为300000；若改成五轮读取1500 Token 摘要，主控该部分为7500，另有 Worker 的60000输入，合计67500，少232500。此收益依赖“原文会被反复重读”的比较基准；只有一次阅读时，增加 Worker 可能更费 Token。并行耗时近似最慢 Worker 加拆分汇总，不是各自耗时之和，但限流和依赖会削弱加速。

## 4. 四种工程冲突的处理

传话失真用结构化契约、原文引用与文件产物，摘要不能替代所有证据。写冲突用隔离目录、工作副本或分支，主控统一集成；共享数据库用版本或事务。递归互派设置全局总预算、最大深度与任务去重，不让每个 Worker 各自生成一棵无限树。状态边界明确分成共享任务板、可公开证据和私有上下文，凭证与无关个人信息不进入交接。

## 5. asyncio Orchestrator-Workers 原型

需 Pydantic v2。模型部分是有类型的本地响应回放，代码实测并行与契约、超时、独立目录；Token usage 为 fixture 预算。真实服务应使用其 usage，不按字符串长度伪造。

```python
import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class Claim(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str
    evidence: str

class WorkerResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    task_id: Literal['paper', 'code', 'config']
    claims: list[Claim]
    open_questions: list[str]
    artifact: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)

async def worker(task_id: str, root: Path, semaphore: asyncio.Semaphore) -> WorkerResult:
    async with semaphore:
        private = root / task_id
        private.mkdir()
        # 每个任务只收到自身输入；fixture 不是现实仓库的研究结论。
        sources = {'paper': ('paper.md#objective', '论文目标为图像恢复'),
                   'code': ('model.py#forward', '接口输入为图像张量'),
                   'config': ('train.json#dataset_version', '数据版本尚未记录')}
        path, statement = sources[task_id]
        context = [{'role': 'system', 'content': f'只核查 {task_id}，返回来源'},
                   {'role': 'user', 'content': path}]
        await asyncio.sleep(0.02)
        artifact = private / 'report.json'
        raw = {'task_id': task_id, 'claims': [{'text': statement, 'evidence': path}],
               'open_questions': ['需要数据快照标识'] if task_id == 'config' else [],
               'artifact': str(artifact), 'input_tokens': 20000, 'output_tokens': 500}
        result = WorkerResult.model_validate(raw)
        artifact.write_text(result.model_dump_json(), encoding='utf-8')
        print('worker complete', task_id, 'private messages', len(context))
        return result

async def orchestrate(root: Path, token_budget: int = 70000) -> dict:
    tasks = ['paper', 'code', 'config']
    # 在并发启动前预留总预算，避免三个任务各自以为有全部预算。
    reservation = 1000 + 200 + len(tasks) * 20500 + 2000 + 800
    if reservation > token_budget:
        raise RuntimeError('全局预算不足，未启动 Worker')
    start = time.perf_counter()
    semaphore = asyncio.Semaphore(3)
    outcomes = await asyncio.gather(*(asyncio.wait_for(worker(t, root, semaphore), 2)
                                      for t in tasks), return_exceptions=True)
    results, failures = [], []
    for task_id, outcome in zip(tasks, outcomes):
        if isinstance(outcome, BaseException):
            failures.append({'task_id': task_id, 'error': type(outcome).__name__})
        else:
            if outcome.task_id != task_id:
                raise ValueError('任务 ID 不匹配')
            path = Path(outcome.artifact).resolve()
            if not path.is_relative_to((root / task_id).resolve()):
                raise ValueError('产物越界')
            results.append(outcome)
    report = {'workers': [r.model_dump() for r in results], 'failures': failures,
              'open_questions': [q for r in results for q in r.open_questions],
              'fixture_total_tokens': reservation, 'seconds': time.perf_counter() - start,
              'status': 'partial' if failures else 'reviewed_with_open_questions'}
    assert all(c.evidence for r in results for c in r.claims)
    return report

with tempfile.TemporaryDirectory() as folder:
    print(json.dumps(asyncio.run(orchestrate(Path(folder))), ensure_ascii=False, indent=2))
```

## 6. 协作协议：任务板比角色名字更重要

### 6.1 分派时交付什么，返回时验收什么

总控给 Worker 的任务包应包含 task_id、目标、输入引用、允许工具、可写目录、截止时间、预算、结果Schema和验收规则。不要只派“你负责研究代码”，因为它没有范围和终点。返回包应区分已验证结论、尚未验证判断和未完成项，并提供可访问产物。总控不能因为返回内容流畅就跳过核验。

比如架构员说“已跑通训练”，验收器至少要看到命令、代码版本、数据标识、退出状态和日志。若它只做了合成张量前向，应写“接口前向通过”，不能升级成完整训练复现。读论文的角色不能替配置角色宣布数据准备完成，角色名称并不赋予跨证据判断权限。

证据粒度要足够支持汇总：文件路径加函数名比整仓库URL更可定位；论文页码或章节比仅给标题更可复查。子任务结论发生冲突时，总控回到来源判断条件和版本，不能让两个Worker通过来回说服彼此消耗预算。冲突本身可作为报告中的未决项。

### 6.2 任务领取、租约与幂等

共享任务板需要原子领取，避免两个Worker同时认为自己是owner。running状态记录owner、开始时间和租约截止；Worker失联后可回收任务，但先检查是否已生成产物或产生外部动作。结果提交应带任务版本，旧Worker迟到的结果不能覆盖新版本结果。

只读调研可以安全重跑，但写入和外部提交必须有幂等策略。分配隔离目录只解决本地文件冲突；如果两个Worker都调用同一个工单系统，仍可能创建重复工单。对共享事务由一个可信执行入口统一提交，比让每个角色拥有相同外部写权限更容易控制。

任务去重不仅按自然语言相似度，还应比较目标、输入版本和预期产物。相似描述可能要求不同版本评估；不同描述可能实际上都在生成同一个文件。去重决策需要保留理由，错误去重会让必要工作被悄悄跳过。

### 6.3 串行、并行与关键路径手算

假设拆分耗时2秒，三个独立Worker分别8、12、6秒，聚合3秒。串行总时长为2+8+12+6+3=31秒；理想并行为2+12+3=17秒，加速约1.82倍，而不是因为有三个Worker就必然3倍。如果第三个Worker必须等待第一个的结果，其完成时间为8+6=14秒，关键路径变为2+14+3=19秒。若服务限流只允许两个并发，还要按实际排队计算。

并行增加峰值请求量与内存，可能触发限流和更高重试率。应设置全局信号量、每服务限流器与失败退避，避免所有Worker同一时间重试形成拥塞。成本优化和延迟优化可能相反：多路投票能缩短等待高质量候选的时间，却增加总Token。报告里同时列总费用、关键路径延迟和成功率。

### 6.4 嵌套深度与全局预算

假设每个Agent最多创建3个子任务，递归深度4，仍可能出现121个节点。给每个节点独立max_steps=10，不代表全局最多10步；最坏可能是1210个局部步骤。需要由总控统一预留和扣除预算，子任务只能使用分配额度，未使用的额度按规则归还，不能每次再向下复制完整预算。

取消也需要沿任务树传播，并区分“停止采样”“停止等待”“工具实际停止”。某个子任务被取消后，已产生的证据和产物可被回收，但没有验证的结果不能混入最终结论。父任务失败时，不应留下无主的外部写动作继续执行。

### 6.5 共享状态最少化

适合共享的是任务目标、已接受证据、产物索引、全局预算和公开状态。私有上下文可包含探索过程、失败草稿与角色专用说明；凭证不应成为任何可自由转发的自然语言消息。对共享状态修改使用版本检查或事务，避免最后写入者覆盖前一人的有效更新。

共享黑板并非“所有人看全部聊天”。可按角色提供只读视图或细粒度写权限，让阅读员只能提交证据候选，集成者负责接受结论。这样的设计同时降低上下文噪声与越权空间。需要复核时可取回原始产物，而不是长期把所有探索过程留在每个Agent的窗口里。

### 6.6 什么证据说明多Agent值得保留

先建立单Agent加同样工具的基线，固定任务集、模型预算、验收器和数据范围。再比较并行系统的质量、总Token、延迟、失败恢复、人工介入和风险。若只是把同样工作复制三份后平均，成功率提升可能来自更多采样预算而非协作结构；需要加入同预算单Agent多次采样对照。

也要比较子任务划分错误带来的失败：漏掉必要角色、重复检索、交接丢条件、合并相互矛盾结论。收益可能只集中在长文档或独立探索任务，不必强求所有简单问题都通过多Agent处理。路由器可以先识别何时值得分派，普通任务仍走简单路径。

### 6.7 部分成功怎样交付

三个Worker中一个失败时，总控先判断失败项是否是结论的必要依赖。如果配置核查缺数据版本，就不能宣称完整可复现；但论文目标和代码接口若已核验，仍可作为明确限定的成果交付。部分成功报告应列每项状态、证据和缺口，不用一个总分掩盖关键依赖失败。

失败Worker的预算未必全部消耗，服务端实际usage和预留额度要结算；工具已产生副作用时，不能因为Worker没有返回就把任务视作未发生。恢复时使用任务ID与产物索引核查已有结果，只重跑需要补齐的部分。这样重试既节省计算，也避免覆盖已验证内容。

### 6.8 总控与评价者的职责边界

总控负责整合和取舍，评价者负责按照明确定义的规则指出缺陷。二者可以是同一模型的不同调用，也可以是不同实现，但模型数量不等于证据独立性。评价者不应自行修改已接受的事实或执行外部写动作；需要新证据时提出具体检索请求，由有权限的执行路径处理。

若评价者一直要求“再完善”，必须追问哪个验收项尚未满足。所有必需项通过后，进一步润色属于可选改进，受剩余预算控制。把验收条件写清楚，能避免多个角色互相要求无限提高质量，也让用户看到实际完成程度。

## 7. 翻车与六道自测

翻车：为角色感强行拆分；所有人共享完整消息导致污染；并发写同文件；摘要缺来源；角色互踢控制权；局部预算之和超过全局上限。

1. **问：多 Agent 一定省 Token 吗？** 答：不，只有隔离减少重复读取或模型异构确有收益时才可能省。
2. **问：Voting 为何会一起错？** 答：候选共享模型、提示和资料，错误相关，不能套独立概率保证。
3. **问：Handoff 必须交接什么？** 答：目标、当前 owner、已验证状态、限制、未决项、证据与返回条件。
4. **问：隔离工作副本解决全部冲突吗？** 答：不，还需主控合并、测试与共享外部资源的事务控制。
5. **问：Worker 失败后可以直接重跑吗？** 答：只读通常可，写动作先查执行状态与幂等记录。
6. **问：本例 65500 是实测模型账单吗？** 答：不是，是明确列项的 fixture 预算；真实调用需 usage 和价格版本。
