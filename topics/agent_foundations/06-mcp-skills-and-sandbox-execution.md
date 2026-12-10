# 06 MCP、Skills 与执行环境：连接标准、操作手册与权限边界

> [导航](README.md) · [上一章](05-rag-and-agentic-retrieval.md) · [下一章](07-workflows-and-multi-agent-systems.md)。行动与协议支柱：接口统一不等于权限自动安全，加载手册不等于已经执行动作。

## 1. USB 接口与岗位手册解决不同问题

MCP 像统一接口，减少每个客户端为每个数据源单独写适配的重复工作。M 个应用、N 个服务从理想化 M×N 对接转向 M+N 个协议实现；认证、语义、权限和兼容测试仍需逐项完成，不是插上就可靠。

Host 是用户应用与权限控制者；Client 在 Host 内负责与 Server 通信；Server 暴露工具、资源和提示模板。Tools 是可调用能力，Resources 是可读取 URI 内容，Prompts 是可选择的模板。某个 Resource 文本可以携带恶意指令，读到它不应改变应用权限。

| 技术 | 所在层 | 作用 | 代价与边界 |
| :--- | :--- | :--- | :--- |
| Function Calling | 模型→Host | 表达工具名称与参数意图 | Host 仍需执行和检查 |
| 普通 Tool | Host 内或服务端 | 执行一个具体能力 | 接口与权限需设计 |
| MCP | Host/Client→Server | 标准发现与通信 | 协议版本、认证、能力支持需匹配 |
| Skill | Agent 的任务知识与资源 | 按需加载工作流程 | 文本可信度、触发范围与脚本权限需管理 |

### 1.1 先固定版本，再解释握手

本章按规划演示 **2025-11-25**：initialize→响应→notifications/initialized→tools/list→tools/call。该版生命周期见 [固定版本规范](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)。截至本教材日期，**2026-07-28** 版采用每请求元数据与 `server/discover`，不再沿用同一握手；见 [新版版本与兼容规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)。实现不能混合这两代字段和状态机。

stdio 使用子进程标准输入输出，通常每行一个 JSON-RPC 消息，stdout 不能混入日志；日志走 stderr。Streamable HTTP 支持网络部署，其认证、Origin、超时和流式处理均需管理。旧 HTTP+SSE 与不同年代的 Streamable HTTP 在会话和头字段上存在差异，按 [当前传输规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) 查对应版本。

```mermaid
sequenceDiagram
  participant H as Host
  participant C as Client
  participant S as Server
  H->>C: 建立受控连接
  C->>S: initialize，2025-11-25
  S->>C: 版本、能力、serverInfo
  C->>S: notifications/initialized
  C->>S: tools/list
  S->>C: 工具 Schema
  C->>S: tools/call
  S->>C: content 与 structuredContent
  C->>H: 返回观察，保留信任边界
```

## 2. 一次完整 JSON-RPC 回放

每个请求有 ID，响应复用该 ID；通知没有 ID，也没有响应。方法不存在是 JSON-RPC error；工具本身失败可用工具结果的 isError 表达，不能混成同一层错误。

```json
[
  {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"lesson-client","version":"1.0"}}},
  {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"lesson-server","version":"1.0"}}},
  {"jsonrpc":"2.0","method":"notifications/initialized"},
  {"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}},
  {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"add","description":"两数求和，只读","inputSchema":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"],"additionalProperties":false}}]}},
  {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"add","arguments":{"a":2,"b":3}}},
  {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"5"}],"structuredContent":{"sum":5},"isError":false}}
]
```

状态为未初始化→已协商→可用→发现工具→执行完成。预算示例：握手与发现消息在宿主网络中交换，**不自动等于全部进入模型上下文**；只有选择注入的工具 Schema 和结果才进入模型输入。假设工具说明 120、调用意图 40、结果 20 Token，则该部分模型预算为 180，不能按 HTTP 字节直接当 Token 费用。

## 3. Skills 三层渐进披露

第一层常驻 name/description 元数据，只用于路由；第二层匹配后读取 `SKILL.md` 的完整指令；第三层按步骤加载 references 或调用 scripts。50 份手册每份 2000 Token 全加载为 100000；若每份元数据 40，加一份完整手册 2000 和参考 1000，则为 5000，少 95000。只是教学预算，实际需 tokenizer 和真实触发率。

```mermaid
flowchart TD
  M["Layer 1：名称与描述，路由目录"] --> T["任务匹配"]
  T --> S["Layer 2：读取 SKILL.md"]
  S --> R["Layer 3：按需读 references 或调用 scripts"]
  R --> V["结果校验与归档"]
```

描述太宽会误触发，太窄会漏触发。手册中的命令和链接仍需按任务授权、来源可信度与执行环境检查。加载一份手册不意味着批准其中所有外部发送或高风险动作。

## 4. CodeAct 与四道执行防线

代码可以组合循环、过滤、绘图和验证，比大量微小工具更灵活，也把副作用范围扩大。四道防线应在运行环境强制：文件系统白名单或挂载边界；默认限制外网出口；CPU/内存/执行时长配额；隔离凭证与生产账户。Python 的 `exec`、路径字符串检查或子进程 timeout 单独都不是安全沙箱。

DOM/Accessibility 树便于稳定定位控件、读取结构；截图坐标可覆盖无语义控件，但依赖分辨率、滚动与视觉状态。两者都需要动作后观察；不能把旧截图坐标连续点击当成可靠执行。

```mermaid
flowchart LR
  A["模型生成代码或动作"] --> H["Host：授权与参数检查"]
  H --> S["执行环境：目录、网络、配额、凭证边界"]
  S --> O["观察退出码、文件、界面状态"] --> V["外部验收"]
  V --> A
```

## 5. JSON-RPC 服务端与客户端原型

独立运行，标准库。通过真实 JSON 序列化边界进行内存传输回放，展示 2025-11-25 消息与状态，不是完整 MCP SDK、HTTP 服务或认证实现。

```python
import json

class Server:
    def __init__(self):
        self.initialized = False
        self.ready = False
    def receive(self, raw: str) -> str | None:
        request = json.loads(raw)
        rid, method = request.get('id'), request.get('method')
        def response(result):
            return json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': result})
        def error(code, message):
            return json.dumps({'jsonrpc': '2.0', 'id': rid,
                               'error': {'code': code, 'message': message}})
        if request.get('jsonrpc') != '2.0':
            return error(-32600, 'Invalid Request')
        if method == 'initialize':
            params = request.get('params', {})
            if params.get('protocolVersion') != '2025-11-25':
                return error(-32602, '本教学原型只支持 2025-11-25')
            self.initialized = True
            return response({'protocolVersion': '2025-11-25', 'capabilities': {'tools': {}},
                             'serverInfo': {'name': 'lesson', 'version': '1.0'}})
        if method == 'notifications/initialized':
            self.ready = self.initialized
            return None
        if not self.ready:
            return error(-32600, '尚未初始化')
        if method == 'tools/list':
            return response({'tools': [{'name': 'add', 'description': '只读两数求和',
                'inputSchema': {'type': 'object', 'properties': {'a': {'type': 'number'},
                'b': {'type': 'number'}}, 'required': ['a', 'b'], 'additionalProperties': False}}]})
        if method == 'tools/call':
            params = request.get('params', {})
            args = params.get('arguments', {})
            if params.get('name') != 'add' or set(args) != {'a', 'b'}:
                return error(-32602, '未知工具或参数字段错误')
            if any(type(v) not in (int, float) for v in args.values()):
                return error(-32602, '参数必须为数值')
            value = args['a'] + args['b']
            return response({'content': [{'type': 'text', 'text': str(value)}],
                             'structuredContent': {'sum': value}, 'isError': False})
        return error(-32601, 'Method not found')

server = Server()
requests = [
    {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-11-25',
     'capabilities': {}, 'clientInfo': {'name': 'client', 'version': '1.0'}}},
    {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
    {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list', 'params': {}},
    {'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
     'params': {'name': 'add', 'arguments': {'a': 2, 'b': 3}}}]
for req in requests:
    raw = json.dumps(req)
    reply = server.receive(raw)
    print('C>', raw, '\nS>', reply)
    if reply is not None:
        parsed = json.loads(reply)
        assert parsed['id'] == req['id']
```

### 5.1 按需加载器

独立运行。为保持标准库实现，解析器仅接受本例简单 frontmatter 的 name/description 行，不声称支持任意 YAML。脚本只返回文本，不执行任何下载或命令。

```python
import re
import tempfile
from pathlib import Path

class Skills:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.catalog = {}
        for path in sorted(self.root.glob('*/SKILL.md')):
            text = path.read_text(encoding='utf-8')
            match = re.match(r'\A---\n(.*?)\n---\n', text, re.S)
            if not match:
                raise ValueError('缺少受支持的 frontmatter')
            meta = {}
            for line in match.group(1).splitlines():
                key, sep, value = line.partition(':')
                if sep:
                    meta[key.strip()] = value.strip().strip('"')
            name = meta.get('name')
            if not name or name in self.catalog or not meta.get('description'):
                raise ValueError('名称、描述缺失或名称重复')
            self.catalog[name] = {'description': meta['description'], 'path': path}
    def metadata(self) -> dict:
        return {name: item['description'] for name, item in self.catalog.items()}
    def load(self, name: str, resource: str = 'SKILL.md') -> str:
        base = self.catalog[name]['path'].parent.resolve()
        path = (base / resource).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise ValueError('资源越界或不存在')
        return path.read_text(encoding='utf-8')

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    home = root / 'review'
    (home / 'references').mkdir(parents=True)
    (home / 'SKILL.md').write_text('---\nname: review\ndescription: 审查本地差异与测试\n---\n先读差异，再核对测试。', encoding='utf-8')
    (home / 'references' / 'checks.md').write_text('核对目标、边界与退出码。', encoding='utf-8')
    skills = Skills(root)
    print('layer 1', skills.metadata())
    print('layer 2', skills.load('review'))
    print('layer 3', skills.load('review', 'references/checks.md'))
```

### 5.2 从教学原型迁移前的核对顺序

首先固定服务器与客户端支持版本，再核对发现、调用、错误和取消的行为。工具发现结果可缓存，但工具版本或权限变化时要失效；发现过一个工具不代表当前用户仍有调用权限。远程服务应通过可信连接与认证识别主体，不接受模型在参数里自称管理员。

然后检查传输失败与工具失败是否分开记录。JSON-RPC解析错误、未知方法、参数不合规属于协议层；业务工具找不到目标或外部请求失败属于执行层，应用要根据不同错误选择重试或停止。对外暴露的Schema也应考虑敏感信息，内部数据库名和凭证字段不应无意进入模型可见目录。

最后核对执行环境：本地stdio服务器继承哪些环境变量、工作目录和文件权限？HTTP服务器能访问哪些后端？浏览器会话是否带有生产账户？统一协议并不减少这些现实权限。将测试服务与真实账户分开，先用固定fixture验证握手与错误路径，再在授权环境里测试真实连接。

资源URI还应被当成带权限的数据标识：模型给出一个看似合法的URI，不代表Server必须读取任意网络地址或本地路径。Server应解析自己的命名空间并限制重定向与后端访问，避免把资源读取接口变成未授权代理。日志里保留资源ID与版本即可，敏感内容按受控存储策略保存。

## 6. 翻车与六道自测

翻车：挂载所有 Server 把 Schema 塞满；混用两代生命周期；stdout 打日志破坏 stdio；把 Skill 当权限授权；把任意 exec 当沙箱；把凭证交给可自由外网执行的代码。

1. **问：MCP 替代 Function Calling 吗？** 答：不，一个连接 Host 与服务，另一个表达模型调用意图，可互补。
2. **问：通知有响应吗？** 答：JSON-RPC 通知无 ID，不发送对应响应。
3. **问：新版仍应 initialize 吗？** 答：先看协议版本，本章旧版需要，新版采用不同生命周期，不能混用。
4. **问：元数据常驻为何节约？** 答：详细手册只在触发时加载，避免每轮重复读取无关正文。
5. **问：路径检查就是安全沙箱吗？** 答：不是，真实安全依赖 OS/容器权限、网络与凭证隔离，也需防竞态与符号链接变化。
6. **问：浏览器点击后做什么？** 答：重新观察页面和目标状态，确认动作结果，再决定下一步。
