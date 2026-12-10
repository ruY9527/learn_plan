# 08 量化与本地服务：省字节，也要核对误差与实际延迟

> [导航](README.md) · [上一章](07-flashattention-pagedattention-and-vllm.md) · [下一章](09-cheatsheet-calculators-and-interview-qa.md)。推理与量化支柱：低比特是数值表示和kernel共同设计，体积小不自动意味着质量与速度都合格。

## 1. 只有十六格的尺子

量化像用有限刻度记录连续高度。离群点把量程拉长，普通数值挤在少数刻度里。但照片压缩只是直觉：LLM中某些小权重误差经大激活放大，会改变输出；权重MSE小也不保证下游任务不退化。

| 格式 | 典型字节 | 特性 | 适用边界 |
| :--- | :--- | :--- | :--- |
| FP32 | 4 | 指数8位、尾数23位 | 状态、归约与基线 |
| FP16 | 2 | 指数5位、尾数10位 | 范围小，需数值保护 |
| BF16 | 2 | 指数8位、尾数7位 | 范围宽，精度更粗，硬件需支持 |
| FP8 | 1 | E4M3/E5M2等变体 | 格式、缩放和Tensor Core支持要匹配 |
| INT8 | 1加尺度 | 整数网格 | 不同W/A和kernel实现不同 |
| INT4 | 0.5加元数据 | 紧凑4-bit码 | 尺度、零点、组大小与打包影响实际内存 |

W4A16只量化权重，通常利于容量和低batch权重带宽；W8A8/FP8联合量化还可能利用专用算术提高prefill吞吐。不能把存储码值直接当所有算子都在该精度计算。

```mermaid
flowchart LR
  F["FP32 / FP16 / BF16 / FP8"] --> P["选择计算与存储精度"]
  I["INT8 / INT4 + 尺度零点"] --> P
  P --> T["Per-Tensor"] --> C["Per-Channel"] --> G["Per-Group"]
  G --> E["质量、吞吐、显存共同验收"]
```

## 2. 对称与非对称公式

一般形式$q=clip(round(x/s)+z,q_{min},q_{max})$，反量化$\hat x=s(q-z)$。本章对称INT4用[-7,7]与z=0，s=max|x|/7；它有15个对称码值，某些kernel采用[-8,7]，不能混口径。非对称用[0,15]，s=(max-min)/15，z=round(-min/s)并限制范围。

零范围张量需定义特殊处理，不能除0。Per-channel/Group分别对指定轴或组求尺度，改善局部量程，增加元数据与访存。group_size=128是常见配置，不是所有格式唯一标准。

### 2.1 四权重逐项验算

x=[-1.2,0.3,0.8,2.4]。对称s=2.4/7=0.342857143，q=[-4,1,2,7]，反量化[-1.371428571,0.342857143,0.685714286,2.4]。误差平方依次为0.0293877551、0.00183673469、0.0130612245、0，总和0.0442857143，MSE=0.0110714286。

非对称s=3.6/15=0.24，z=5，q=[0,6,8,15]，反量化[-1.2,0.24,0.72,2.4]。误差平方[0,0.0036,0.0064,0]，MSE=0.0025。本例非对称更好，不能推出所有分布都更好。round并列规则与浮点表示可能影响边界码，应固定实现并用容差核验。

## 3. 离群点与算法选型

| 方法 | 主要思想 | 校准/计算 | 边界 |
| :--- | :--- | :--- | :--- |
| LLM.int8 | 识别离群通道并用更高精度路径 | 混合计算 | 实际速度取决于比例与kernel |
| SmoothQuant | 等价缩放把激活难度迁向权重 | 校准激活，常用于W8A8 | 缩放后仍需量化与kernel支持 |
| GPTQ | 近似二阶信息指导量化与误差补偿 | 校准样本与优化过程 | 校准覆盖与块策略影响结果 |
| AWQ | 激活统计识别敏感通道，缩放保护 | 不需梯度，搜索缩放 | 并非固定保留1%浮点旁路 |
| GGUF/K-quants | GGUF容器与块/混合量化格式 | llama.cpp等实现 | 文件名不等于所有参数恰好同bit |

对行输入X与W:(C,O)，SmoothQuant的等价变换为$XW=(XD_s^{-1})(D_sW)$。AWQ也使用等价通道缩放，但目标、搜索与量化设计不同；不要把一段缩放演示直接叫完整AWQ实现。[AWQ论文](https://arxiv.org/abs/2306.00978)强调参考激活分布识别重要通道。

```mermaid
flowchart TD
  Q["部署约束与误差来源"] --> A["GPU低batch权重带宽：评估W4A16/AWQ/GPTQ"]
  Q --> S["权重+激活算术：评估SmoothQuant/FP8等"]
  Q --> G["CPU/混合本地：匹配GGUF与kernel"]
  A --> E["校准集 + 独立业务回归"]
  S --> E
  G --> E
```

GGUF是文件容器，Q4_K_M等表示具体量化组合与元数据约定，不是单一数学算法。某些关键张量用更高bit，因此文件大小不能仅按参数×0.5算。模型小可能更敏感，但“小模型必然INT4崩坏”也需具体实验，不作为通用断言。

## 4. 完整实验一：Per-Tensor、Per-Group与激活感知缩放

NumPy独立运行。W按`(out,in)`存储，组沿输入轴。前半激活用于校准，后半用于评估输出MSE；搜索缩放是AWQ风格教学原型，不是完整算法或真实模型性能保证。含离群激活的构造用于观察保护机制，不要求所有数据都有同倍改善。

```python
import numpy as np
rng=np.random.default_rng(7)
def quantize(x,group_size=None,asymmetric=False):
    shape=x.shape
    if group_size is None:
        grouped=x.reshape(1,-1)
    else:
        if shape[-1]%group_size:raise ValueError('组大小须整除最后一维')
        grouped=x.reshape(-1,group_size)
    if asymmetric:
        low,high=grouped.min(-1,keepdims=True),grouped.max(-1,keepdims=True)
        scale=np.maximum((high-low)/15,1e-12);zero=np.clip(np.round(-low/scale),0,15)
        q=np.clip(np.round(grouped/scale)+zero,0,15)
        restored=(q-zero)*scale
    else:
        scale=np.maximum(np.abs(grouped).max(-1,keepdims=True)/7,1e-12)
        q=np.clip(np.round(grouped/scale),-7,7);restored=q*scale
    return restored.reshape(shape)
x=np.array([-1.2,.3,.8,2.4])
sym,asym=quantize(x),quantize(x,asymmetric=True)
assert np.isclose(np.mean((sym-x)**2),.01107142857142858)
assert np.isclose(np.mean((asym-x)**2),.0025)
W=rng.normal(0,.1,(16,256));W[:,0]=.1;W[:,1]=3
X=rng.normal(size=(512,256));X[:,0]*=100
cal,test=X[:256],X[256:]
baseline=test@W.T
for group in [None,128]:
    for affine in [False,True]:
        restored=quantize(W,group,affine)
        print('group',group,'asym',affine,'weight MSE',np.mean((restored-W)**2),
              'test output MSE',np.mean((test@restored.T-baseline)**2))
best=None
activation=np.maximum(np.abs(cal).mean(0),1e-8)
for alpha in np.linspace(0,1,21):
    scale=activation**alpha
    scale/=np.sqrt(scale.min()*scale.max())
    restored=quantize(W*scale[None,:],128)/scale[None,:]
    error=np.mean((cal@restored.T-cal@W.T)**2)
    if best is None or error<best[0]:best=(error,alpha,restored)
raw_error=np.mean((test@quantize(W,128).T-baseline)**2)
protected_error=np.mean((test@best[2].T-baseline)**2)
assert protected_error<raw_error
print('AWQ-style alpha',best[1],'held-out output error',protected_error,
      'raw/protected ratio',raw_error/protected_error)
```

## 5. 服务启动：只绑定授权环境

以下启动命令要求已有兼容模型文件和服务环境，不在教材生成时自动下载或发布。AWQ路径用环境变量提供，不把不存在的模型名字当有效权重。

```powershell
vllm serve $env:AWQ_MODEL_DIR --quantization awq --enable-prefix-caching --max-model-len 8192 --gpu-memory-utilization 0.85 --host 127.0.0.1 --port 8000
```

参数支持、默认值与量化kernel随版本变化，按[当前vLLM serve参考](https://docs.vllm.ai/en/latest/cli/serve/)和锁定环境验证。gpu-memory-utilization是进程预算控制，不是显卡无条件可用比例；max-model-len还应符合KV预算。Windows是否直接支持所选GPU引擎，应按其平台文档确认，常见部署使用兼容Linux环境。

Ollama可通过包含本地GGUF路径的Modelfile创建模型再运行，llama.cpp可控制GPU offload层数。它们也需同样核对模板、停止符与上下文，不能只测“成功吐字”。兼容HTTP接口可接前面Agent和LangChain，但兼容字段不保证所有扩展参数一致。

### 5.1 已有本地GGUF的Ollama导入

假设已授权的单文件权重位于当前目录的model.gguf，先创建以下Modelfile。路径应指向实际文件；不支持的架构不会因扩展名正确就能导入。

```text
FROM ./model.gguf
PARAMETER num_ctx 8192
PARAMETER temperature 0
```

然后执行下列命令。它们会创建本地模型条目并启动交互生成，是读者的可选部署步骤，本次教材验收未代用户运行。若GGUF未携带正确模板，需从该模型的可信发布材料补齐TEMPLATE与停止标记，再进行多轮回归，不能套任意其他家族的模板。导入流程参见[Ollama官方说明](https://github.com/ollama/ollama/blob/main/docs/import.mdx)。

```powershell
ollama create course-local -f ./Modelfile
ollama run course-local
```

## 6. 完整实验二：OpenAI兼容SSE压测客户端

标准库独立运行，默认只校验解析器fixture；`--url`显式指定可信本地或授权服务才发请求，`--model`为服务暴露名称。报告TTFT、后续分片间隔和usage；SSE分片不是Token，因此只有服务usage可用于精确Token吞吐，不能把分片数冒充Token数。

```python
import argparse
import json
import os
import time
import urllib.request
import statistics
def parse_line(line):
    text=line.decode('utf-8').strip()
    if not text.startswith('data:'):return None
    payload=text[5:].strip()
    return 'done' if payload=='[DONE]' else json.loads(payload)
def run(url,model,prompt):
    body={'model':model,'messages':[{'role':'user','content':prompt}],
          'stream':True,'stream_options':{'include_usage':True},'max_tokens':64,'temperature':0}
    headers={'Content-Type':'application/json'}
    if os.getenv('LOCAL_API_KEY'):headers['Authorization']='Bearer '+os.environ['LOCAL_API_KEY']
    request=urllib.request.Request(url,data=json.dumps(body).encode(),headers=headers)
    start=time.perf_counter();arrivals=[];usage=None
    with urllib.request.urlopen(request,timeout=60) as response:
        for line in response:
            event=parse_line(line)
            if event=='done':break
            if not event:continue
            if event.get('usage'):usage=event['usage']
            for choice in event.get('choices',[]):
                if choice.get('delta',{}).get('content'):arrivals.append(time.perf_counter())
    end=time.perf_counter()
    completion=usage.get('completion_tokens') if usage else None
    intervals=[b-a for a,b in zip(arrivals,arrivals[1:])]
    return {'seconds':end-start,'ttft':arrivals[0]-start if arrivals else None,
            'mean_content_chunk_interval':statistics.mean(intervals) if intervals else None,
            'content_chunks':len(arrivals),'usage':usage,
            'end_to_end_output_tps':completion/(end-start) if completion is not None else None}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--url');ap.add_argument('--model')
    ap.add_argument('--requests',type=int,default=3);args=ap.parse_args()
    assert parse_line(b'data: [DONE]\n')=='done'
    assert parse_line(b': heartbeat\n') is None
    if not args.url:
        print('SSE parser fixture passed; no server requested');return
    if not args.model or args.requests<1:raise ValueError('需有效model与请求数')
    rows=[run(args.url,args.model,'解释KV缓存，用三句话。') for _ in range(args.requests)]
    print(json.dumps(rows,ensure_ascii=False,indent=2))
    times=sorted(r['seconds'] for r in rows)
    print('median seconds',statistics.median(times),'max seconds',times[-1])
if __name__=='__main__':main()
```

真正高并发压测还应控制到达率、并发、输入输出长度分布、冷/热缓存、失败率与P95/P99。以上串行客户端是协议与基本时序起点，不宣称测得容量上限。量化上线还要独立业务集、PPL/格式、安全与长上下文回归。

## 7. 踩坑实录与六道自测

1. **只按权重MSE排名**：小权重误差可能经大激活放大。校准集用于选参数，独立集比较输出误差和业务质量，不能只看被压缩矩阵自身。

2. **量化格式与kernel不匹配**：同为4-bit也可能有不同打包、零点和组约定。核对checkpoint元数据、引擎支持与硬件，先小输入启动再测性能。

3. **把SSE分片数当Token数**：一个content事件可含多个Token，也可能只含角色或usage。TTFT只看首个有效内容，Token吞吐用服务usage或指定tokenizer核验。

4. **校准集同时充当测试集**：缩放搜索已使用该数据，测试误差会偏乐观。按来源和任务划分，覆盖真实长度与激活分布，并保留未参与搜索的独立样本。

5. **GGUF当单一量化算法**：它是容器，张量可采用不同bit和块布局。读取实际张量类型与文件元数据，不能只从文件名推断每参数固定0.5字节。

6. **显存变小就直接发布**：格式、停止行为与长窗可能退化。先固定模板和采样比较质量，再压测延迟、失败率与容量，保留可回退的旧配置。

1. **问：本例对称与非对称MSE？** 答：约0.01107143与0.0025，限于给定四权重和round规则。
2. **问：W4A16会自动量化KV吗？** 答：不会，KV精度独立配置。
3. **问：AWQ保护依据？** 答：参考激活统计与输出敏感性，不只是找最大权重。
4. **问：Q4_K_M等于所有参数4bit？** 答：不，是具体混合块格式与容器约定，含元数据和不同张量精度。
5. **问：每SSE块就是一个Token？** 答：不是，块可含多Token或元数据，用usage核对。
6. **问：INT4是否一定提速？** 答：取决于带宽、反量化、kernel、batch和质量约束，必须实测。
