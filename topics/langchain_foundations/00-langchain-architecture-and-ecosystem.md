# 00 架构与生态：先分清接口、能力与运行时

> [导航](README.md) · [下一章](01-models-messages-prompts-and-structured-output.md)。本章建立四根支柱的地图，重点是核心抽象：选择足够解决问题的工具层，而不是一次装完所有集成。

## 1. 从巨型工具箱到标准积木

一个工具箱里同时塞数据库驱动、PDF解析器、模型客户端和状态机，会让“只想调用一次模型”的项目承担很多无关依赖。模块化生态像把螺丝标准、工具、机床和质量记录分开：标准接口让组合容易，但每块积木仍有自己的能力限制与维护版本。

### 1.1 六层包职责

| 分发包与导入命名空间 | 核心职责 | 常用对象 | 边界与成本 |
| :--- | :--- | :--- | :--- |
| `langchain-core` / `langchain_core` | 模型、消息、工具、Runnable等协议 | `BaseChatModel`、`AIMessage`、`RunnableLambda` | 不是零依赖，也不自带所有厂商模型 |
| provider包 | 把厂商服务映射到统一接口 | `langchain_openai.ChatOpenAI`等 | 原生能力、鉴权和参数仍有差异 |
| `langchain` | 当前高级应用入口与便捷工厂 | `init_chat_model`、`create_agent` | 不再把所有历史类都放在旧聚合路径 |
| `langchain-community` / `langchain_community` | 社区Loader、检索器和存储适配 | `BM25Retriever`等 | 具体集成可能要额外安装驱动 |
| `langgraph` | 有状态控制流与可恢复执行 | `StateGraph`、`Command`、`Send` | 存储扩展与部署仍需配置 |
| `langsmith` | Trace、数据集、评测与实验比较 | `traceable`、`evaluate` | 本地评分与云端上传是不同动作 |

pip包名用连字符，Python模块常用下划线，不要直接把安装名写到import语句里。`langchain-text-splitters`、checkpoint-sqlite/postgres和MCP adapters也是独立分发包，各自有版本；不能假设安装langchain就自动拥有所有功能。

```mermaid
flowchart TD
  C["Core：消息、模型、工具、Runnable"] --> P["Provider：模型能力适配"]
  C --> E["Community：检索与数据集成"]
  C --> L["LangChain：便捷应用入口"]
  C --> G["LangGraph：状态与控制流"]
  P --> G
  E --> G
  L --> S["LangSmith：Trace 与 Eval"]
  G --> S
  G --> D["Checkpoint/Store 存储后端"]
```

图中箭头表示教学上的组合关系，不是完整安装依赖图。实际依赖以包元数据和解析器结果为准。接口兼容也不等于能力相同：能invoke的模型未必支持工具调用、图片或原生JSON Schema。

### 1.2 一个请求经过哪些层

用户字典进入Prompt模板，模板返回`ChatPromptValue`；模型适配层把Message对象转换成厂商请求；响应转换成`AIMessage`；输出解析或结构化包装再生成业务对象。LCEL负责连接这些对象，LangGraph在需要时决定下一步，LangSmith通过回调和装饰器记录运行。

调试时先确定错误发生在那一层：模板缺变量是输入契约问题，401是鉴权问题，Schema不支持是模型能力或参数问题，Reducer冲突是图状态合并问题。把所有错误都归为“LangChain不稳定”不能指向修复。

## 2. 版本演进与迁移对比区

早期聚合包路径被拆分，并不意味着所有旧名字都立即消失。当前生态还可能通过兼容包保留历史实现；“还能import”只证明包中有该对象，不证明它是新项目的首选。

| ❌ 过时教程中的推荐路线，勿照搬 | ✅ 现代替代 | 验证重点 |
| :--- | :--- | :--- |
| LLMChain | `prompt \| model \| parser` | 输入变量与输出类型 |
| SequentialChain | LCEL或清晰的Python函数 | 中间字典键，不靠隐式变量 |
| ConversationBufferMemory | 图消息状态与Checkpointer | thread与保存后端 |
| 旧AgentExecutor/initialize_agent | 当前`create_agent`或自定义StateGraph | 工具路由、停止与恢复 |
| 旧chat_models聚合导入 | provider包或`init_chat_model` | provider依赖与实际能力 |

新项目不必先经历一遍历史API。阅读旧项目时则先固定依赖、运行基线、记录输入输出和行为，再逐步迁移；同时改模型、Prompt、状态和存储会失去比较基准。迁移成功不仅是ImportError消失，还包括工具选择、消息配对、输出格式、预算与恢复行为保持预期。

`PydanticOutputParser`是文本到对象的工具，仍可用于不支持结构化输出的模型；它不等于原生约束解码。预构建Agent也要看具体版本：本专题快速原型使用当前`langchain.agents.create_agent`，需要精确控制时用`StateGraph`，不把旧预构建函数永久称为最新入口。

## 3. 原生SDK、LCEL与LangGraph怎样选

| 方案 | 合适的问题 | 优势 | 付出的工程成本 |
| :--- | :--- | :--- | :--- |
| 原生SDK+Python | 一次提取、少量固定调用、极简循环 | 依赖少，协议直接 | 自己实现模型适配、记录和恢复 |
| Core+LCEL | 线性链、简单DAG、多模型组合 | 统一invoke/batch/stream，便于嵌套观察 | 类型和键仍要自己设计 |
| LangGraph | 循环、状态合并、暂停、分支、恢复 | 控制流与存档显式 | State、Reducer、线程与后端要认真建模 |

```mermaid
flowchart TD
  Q["需要解决的流程"] --> A["单次或简单固定调用：原生 SDK"]
  Q --> B["线性/简单 DAG 组合：LCEL"]
  Q --> C["循环、审批、持久恢复：LangGraph"]
  C --> V["先明确 State、验收与副作用边界"]
```

框架可以降低重复代码，不能替你决定任务目标、证据充分性和权限。换provider字符串能保留应用接口，却可能改变结构化能力、工具参数约定、上下文容量与成本；所谓统一调用应理解为“统一表层协议并明确能力差异”。[官方模型接口文档](https://docs.langchain.com/oss/python/langchain/models)也要求按provider能力配置。

## 4. 环境：隔离、固定和可回退

在项目自己的虚拟环境安装，而不是覆盖科研训练环境。创建环境后先验证解释器路径，再安装本章所需包，运行`pip check`并导出版本。使用uv同样应把解析结果锁定，不能把一条永远安装latest的命令当作可复现记录。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install langchain langchain-openai langgraph langsmith
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m pip freeze > requirements.lock.txt
```

本次教材验证基线为LangChain 1.5.3、Core 1.9.3、LangGraph 1.3.1、LangSmith 0.16.10；完整依赖清单随验证报告保存。这是一组实测组合，不是声称所有未来版本均兼容。Windows可直接用环境解释器执行，不必先改变PowerShell脚本策略。

在线密钥可由操作系统环境或本地不提交的.env提供。`.env`不会天然自动加载，若使用python-dotenv需显式调用并避免覆盖已有可信配置。日志只记录模型标识、请求ID、usage和错误类别，不打印Authorization或整个环境。模型服务地址也应来自可信配置，不能让检索文档随意改写base_url。

## 5. 完整实验：多模型统一调用与Token统计

独立保存运行。默认两个本地`BaseChatModel`实现，实际使用Core的invoke与AIMessage数据结构；fixture里的Token是指定测试值，不是分词计量。设`LC_LIVE=1`并提供`LC_MODEL_SPECS` JSON列表才调用在线服务。OpenAI/Anthropic/Google各需要对应provider包与账户；兼容接口分支使用`COMPAT_BASE_URL/COMPAT_API_KEY`。

```python
import json
import os
from typing import Any
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

class MeteredFixture(BaseChatModel):
    label: str
    @property
    def _llm_type(self) -> str:
        return 'metered-fixture'
    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        answer = AIMessage(content=f'{self.label}: 已收到 {len(messages)} 条消息',
            usage_metadata={'input_tokens': 12, 'output_tokens': 8, 'total_tokens': 20,
                            'input_token_details': {'cache_read': 0}},
            response_metadata={'fixture': True, 'provider_label': self.label})
        return ChatResult(generations=[ChatGeneration(message=answer)])

def build(spec: str) -> BaseChatModel:
    if spec.startswith('fixture:'):
        return MeteredFixture(label=spec.split(':', 1)[1])
    if spec.startswith('compatible:'):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=spec.split(':', 1)[1],
                          base_url=os.environ['COMPAT_BASE_URL'],
                          api_key=os.environ['COMPAT_API_KEY'], timeout=30, max_retries=1)
    # 例如 openai:<账户支持模型>；只发送该provider支持的公共参数。
    return init_chat_model(spec, timeout=30, max_retries=1)

specs = (json.loads(os.environ['LC_MODEL_SPECS']) if os.getenv('LC_LIVE') == '1'
         else ['fixture:provider-a', 'fixture:provider-b'])
totals = {'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0}
for spec in specs:
    model = build(spec)
    reply = model.invoke([HumanMessage(content='用一句话解释模型接口统一。')],
                         config={'tags': ['chapter-00'], 'metadata': {'spec': spec}})
    usage = reply.usage_metadata
    print('model', spec, 'content', reply.content,
          'usage_metadata', usage, 'response_metadata', reply.response_metadata)
    if usage is None:
        print('该响应未返回标准usage，不能把缺失值当成零消耗')
        continue
    for key in totals:
        totals[key] += usage[key]
    print('cache_read', usage.get('input_token_details', {}).get('cache_read'))
print('reported totals', totals)
if os.getenv('LC_LIVE') != '1':
    assert totals == {'input_tokens': 24, 'output_tokens': 16, 'total_tokens': 40}
```

数据流是`list[HumanMessage]→BaseChatModel.invoke→ChatResult→AIMessage`。应用直接接收Message而不是自己解析厂商choices。`response_metadata`保留provider特有字段，统一Token优先看`usage_metadata`，缓存细项通常在`input_token_details`；不假设所有服务都用相同原始字典。

### 5.1 为什么统计还需要结束状态

没有返回usage不等于没有费用；流式调用可能在结束片段才提供统计，途中断开后还可能发生部分计费。总成本要按实际输入、缓存输入、输出及价格版本计算，不能只把total_tokens乘一个统一单价。批量和重试同样会产生调用，应把每次尝试纳入Trace，而不是只记录最终成功那次。

模型切换后先跑固定小测试：普通文本、结构化结果、工具调用、流式、超时与拒绝。接口上的同一个timeout参数不代表所有provider都以相同方式取消远端推理；max_retries也只管客户端层，外部业务动作的幂等仍由应用控制。

## 6. 踩坑实录

1. 手动把Core降到旧版却保留新LangChain，依赖解析冲突；用隔离环境和`pip check`复现，不靠随机试版本。
2. 从历史聚合路径导入provider，遇弃用警告；按上面的迁移对比区更换现代路径。
3. 安装Community后仍缺PDF驱动；包提供接口不代表每个可选集成都已安装。
4. provider切换后硬传原生Schema方法，服务不支持；先查能力，再选函数调用或本地校验路径。
5. 把缺失usage记为0，成本被低估；显式记录unknown并补服务侧数据。
6. 把.env、完整Prompt与凭证一起上传Trace；配置与日志分级，默认不记录秘密。

## 7. 六道自测与完整答案

1. **问：Core为何不是模型服务？** 答：它定义协议和基础对象，具体厂商请求由provider适配；本地测试模型也可实现同一协议。
2. **问：包版本必须都相同吗？** 答：不，不同分发独立发布，按依赖约束求兼容组合并锁定。
3. **问：只做一次分类需上图吗？** 答：通常不需要，单次调用加校验足够；有循环和恢复需求再引入图。
4. **问：usage_metadata缺失说明免费吗？** 答：不能推断，说明该响应未提供统一统计，需记录缺失并核对服务账单。
5. **问：切模型只改字符串就完全等价？** 答：统一调用形式可以保留，但能力、输出、预算与错误行为需要重新验证。
6. **问：框架能保证Agent安全吗？** 答：不能，工具权限、信任边界、幂等与验收仍属于应用设计。
