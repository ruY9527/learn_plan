"""Day 20 实战：≤60 行纯 Python 手写最小 Tool-Calling 循环（零框架依赖）。

核心验证目标：
1. 标准 Function Schema 定义 + 本地工具注册表（Tool Registry）
2. ≤60 行纯 Python 核心 Agent Loop：支持多工具并行调用、tool_call_id 精确配对、异常回填自愈、输出截断与 max_turns 熔断
3. 挂载两个真实仓库工具：
   - read_daily_note: 安全读取本仓库 daily/ 下的真实学习笔记（含路径穿越防护）
   - compute_hsi_metrics: 纯 Python 精确计算高光谱 B×N 矩阵的 mPSNR (dB) 与 SAM (deg)
4. 4 组本地确定性场景验证（零 API 额度消耗，100% 可复现）：
   - 场景 1：单轮并行双工具调用（Parallel Tool Calls）
   - 场景 2：非法 JSON 参数 + 文件不存在 → 错误回填模型自愈（Self-Healing）
   - 场景 3：幻觉工具名 + 路径穿越攻击拦截（Whitelist & Sandbox Guardrail）
   - 场景 4：死循环熔断（max_turns Circuit Breaker）
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
DAILY_DIR = REPO_ROOT / "daily"


# ---------------------------------------------------------------------------
# 1. 两个真实工具实现（读取 daily/ 笔记 + 计算 HSI mPSNR / SAM）
# ---------------------------------------------------------------------------
def read_daily_note(date_prefix: str, max_chars: int = 400) -> dict[str, Any]:
    """安全读取 daily/ 目录下指定日期前缀的笔记摘要与前若干字符。"""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_prefix):
        raise ValueError(
            f"非法日期格式 '{date_prefix}'：仅允许 YYYY-MM-DD，禁止路径符号或穿越。"
        )
    matches = sorted(DAILY_DIR.glob(f"{date_prefix}-*.md"))
    if not matches:
        recent = [p.name[:10] for p in sorted(DAILY_DIR.glob("2026-*.md"))[-5:]]
        raise FileNotFoundError(
            f"未找到日期 {date_prefix} 的笔记。最近可用日期: {recent}"
        )
    note_path = matches[0].resolve()
    if DAILY_DIR.resolve() not in note_path.parents:
        raise PermissionError("路径越界：仅允许读取 daily/ 目录内文件。")

    text = note_path.read_text(encoding="utf-8")
    topic_m = re.search(r"^topic:\s*(.+)$", text, re.MULTILINE)
    track_m = re.search(r"^track:\s*(.+)$", text, re.MULTILINE)
    summary_m = re.search(r"^summary:\s*(.+)$", text, re.MULTILINE)
    tldr_m = re.search(r"> \*\*今日 3 条硬核精华[\s\S]*?(?=\n\n)", text)
    snippet = (tldr_m.group(0) if tldr_m else text[:max_chars])[:max_chars]

    return {
        "file": f"daily/{note_path.name}",
        "track": track_m.group(1).strip() if track_m else "unknown",
        "topic": topic_m.group(1).strip() if topic_m else note_path.stem,
        "summary": summary_m.group(1).strip() if summary_m else "",
        "snippet": snippet,
    }


def compute_hsi_metrics(
    gt: list[list[float]],
    pred: list[list[float]],
    data_range: float = 1.0,
) -> dict[str, Any]:
    """纯 Python 计算高光谱矩阵 Z ∈ R^(B×N) 的 mPSNR (dB) 与 SAM (deg)。"""
    if not gt or not pred or len(gt) != len(pred):
        raise ValueError("gt 与 pred 的波段数 B 必须非空且相等。")
    bands = len(gt)
    pixels = len(gt[0])
    if pixels == 0 or any(len(r) != pixels for r in gt) or any(len(r) != pixels for r in pred):
        raise ValueError("gt 与 pred 必须是形状一致的二维矩阵 B×N。")
    if data_range <= 0:
        raise ValueError("data_range 必须大于 0。")

    # 1) mPSNR: 逐波段计算 PSNR 后取平均
    psnr_list: list[float] = []
    for b in range(bands):
        mse = sum((gt[b][n] - pred[b][n]) ** 2 for n in range(pixels)) / pixels
        psnr_b = 100.0 if mse < 1e-12 else 10.0 * math.log10((data_range**2) / mse)
        psnr_list.append(psnr_b)
    mpsnr = sum(psnr_list) / bands

    # 2) SAM: 逐像素计算光谱向量夹角 (度) 后取平均
    sam_list: list[float] = []
    for n in range(pixels):
        dot = sum(gt[b][n] * pred[b][n] for b in range(bands))
        norm_g = math.sqrt(sum(gt[b][n] ** 2 for b in range(bands)))
        norm_p = math.sqrt(sum(pred[b][n] ** 2 for b in range(bands)))
        if norm_g < 1e-12 or norm_p < 1e-12:
            raise ValueError(f"第 {n} 个像素光谱向量范数为 0，无法计算 SAM。")
        cos_theta = max(-1.0, min(1.0, dot / (norm_g * norm_p)))
        sam_list.append(math.degrees(math.acos(cos_theta)))
    sam_deg = sum(sam_list) / pixels

    return {
        "shape": f"{bands}x{pixels}",
        "mPSNR_dB": round(mpsnr, 4),
        "SAM_deg": round(sam_deg, 4),
    }


# ---------------------------------------------------------------------------
# 2. Function Schema 声明与工具注册表
# ---------------------------------------------------------------------------
TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_daily_note",
            "description": "按 YYYY-MM-DD 日期前缀读取本仓库 daily/ 目录下的学习笔记元数据与精华摘要。",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "date_prefix": {
                        "type": "string",
                        "description": "严格 YYYY-MM-DD 格式日期，例如 2026-12-16。",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "摘要最大返回字符数，默认 400。",
                    },
                },
                "required": ["date_prefix"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_hsi_metrics",
            "description": "计算高光谱真值矩阵 gt 与预测矩阵 pred (形状均为 B×N) 的 mPSNR (dB) 和 SAM (deg)。",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "gt": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": "真值高光谱矩阵，形状 B×N。",
                    },
                    "pred": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": "融合预测矩阵，形状 B×N。",
                    },
                    "data_range": {
                        "type": "number",
                        "description": "动态范围 MAX，默认 1.0。",
                    },
                },
                "required": ["gt", "pred"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "read_daily_note": read_daily_note,
    "compute_hsi_metrics": compute_hsi_metrics,
}


# ---------------------------------------------------------------------------
# 3. 核心：≤60 行纯 Python 最小 Tool-Calling 循环（无任何外部框架）
# ---------------------------------------------------------------------------
def execute_tool_safely(
    name: str,
    raw_arguments: str,
    registry: dict[str, Callable[..., Any]],
    max_output_chars: int = 1200,
) -> tuple[bool, str]:
    """解析参数、校验白名单、捕获异常并截断超长输出，永不让异常打崩主循环。"""
    if name not in registry:
        payload = {"ok": False, "error": f"Unknown tool: '{name}'", "available_tools": list(registry)}
        return False, json.dumps(payload, ensure_ascii=False)
    try:
        kwargs = json.loads(raw_arguments)
        if not isinstance(kwargs, dict):
            raise ValueError("arguments 必须解析为 JSON 对象 (dict)。")
        result = registry[name](**kwargs)
        serialized = json.dumps({"ok": True, "data": result}, ensure_ascii=False)
    except Exception as exc:  # 捕获 JSONDecodeError / TypeError / ValueError / FileNotFoundError 等
        serialized = json.dumps(
            {"ok": False, "error_type": type(exc).__name__, "error": str(exc)},
            ensure_ascii=False,
        )
        return False, serialized
    if len(serialized) > max_output_chars:
        serialized = serialized[:max_output_chars] + "...[TRUNCATED]"
    return True, serialized


def run_tool_agent(
    user_query: str,
    llm_call: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]],
    registry: dict[str, Callable[..., Any]] = TOOL_REGISTRY,
    tools_schema: list[dict[str, Any]] = TOOLS_SCHEMA,
    max_turns: int = 5,
) -> dict[str, Any]:
    """≤45 行核心 Agent Loop：请求模型 → 解析 tool_calls → 并行执行回填 → 熔断收束。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "你是 BaoyLab 科研助手，仅使用已注册工具并如实汇报观测结果。"},
        {"role": "user", "content": user_query},
    ]
    stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "status": "running", "trace": []}

    for turn in range(1, max_turns + 1):
        stats["turns"] = turn
        assistant_msg = llm_call(messages, tools_schema)
        messages.append(assistant_msg)

        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            stats["status"] = "completed"
            return {"answer": assistant_msg.get("content", ""), "messages": messages, "stats": stats}

        for tc in tool_calls:
            stats["tool_calls"] += 1
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]
            ok, observation = execute_tool_safely(fn_name, fn_args, registry)
            if not ok:
                stats["tool_errors"] += 1
            stats["trace"].append({"turn": turn, "id": tc["id"], "tool": fn_name, "ok": ok})
            messages.append(
                {"role": "tool", "tool_call_id": tc["id"], "name": fn_name, "content": observation}
            )

    stats["status"] = "max_turns_exceeded"
    return {
        "answer": f"[CIRCUIT BREAKER] 已达最大轮次上限 max_turns={max_turns}，终止循环以防无限烧 Token。",
        "messages": messages,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# 4. 4 组本地确定性 Mock LLM（验证真实协议交互、自愈与熔断）
# ---------------------------------------------------------------------------
def make_scenario_1_parallel_llm() -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]:
    """场景 1：Turn 1 并行发起 2 个工具调用；Turn 2 汇总真实工具观测值。"""
    step = {"n": 0}

    def _call(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        step["n"] += 1
        if step["n"] == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_note_01",
                        "type": "function",
                        "function": {
                            "name": "read_daily_note",
                            "arguments": json.dumps({"date_prefix": "2026-12-16", "max_chars": 160}),
                        },
                    },
                    {
                        "id": "call_metric_02",
                        "type": "function",
                        "function": {
                            "name": "compute_hsi_metrics",
                            "arguments": json.dumps(
                                {
                                    "gt": [[0.8, 0.4], [0.6, 0.5], [0.2, 0.9]],
                                    "pred": [[0.78, 0.42], [0.61, 0.49], [0.21, 0.88]],
                                    "data_range": 1.0,
                                }
                            ),
                        },
                    },
                ],
            }
        tool_obs = [json.loads(m["content"])["data"] for m in messages if m["role"] == "tool"]
        note_info, metric_info = tool_obs[0], tool_obs[1]
        return {
            "role": "assistant",
            "content": (
                f"已并行完成两项核验：(1) 读取 {note_info['file']}（主题：{note_info['topic']}）；"
                f"(2) {metric_info['shape']} 高光谱样本评测结果：mPSNR={metric_info['mPSNR_dB']} dB，"
                f"SAM={metric_info['SAM_deg']}°。"
            ),
        }

    return _call


def make_scenario_2_self_heal_llm() -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]:
    """场景 2：Turn 1 传错日期与坏 JSON → 收到错误回填 → Turn 2 自主修正 → Turn 3 交付。"""
    step = {"n": 0}

    def _call(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        step["n"] += 1
        if step["n"] == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_bad_date",
                        "type": "function",
                        "function": {
                            "name": "read_daily_note",
                            "arguments": json.dumps({"date_prefix": "2026-12-99"}),
                        },
                    },
                    {
                        "id": "call_bad_json",
                        "type": "function",
                        "function": {
                            "name": "compute_hsi_metrics",
                            "arguments": '{"gt": [[0.5, 0.5]], "pred": [[0.5]]',  # 故意缺失右括号
                        },
                    },
                ],
            }
        if step["n"] == 2:
            # 模拟模型读取上一轮 role=tool 中的错误反馈后，修正日期与合法 JSON
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_fix_date",
                        "type": "function",
                        "function": {
                            "name": "read_daily_note",
                            "arguments": json.dumps({"date_prefix": "2026-12-15", "max_chars": 140}),
                        },
                    },
                    {
                        "id": "call_fix_metric",
                        "type": "function",
                        "function": {
                            "name": "compute_hsi_metrics",
                            "arguments": json.dumps(
                                {
                                    "gt": [[0.5, 0.8], [0.4, 0.7], [0.3, 0.6]],
                                    "pred": [[0.5, 0.79], [0.41, 0.7], [0.3, 0.61]],
                                }
                            ),
                        },
                    },
                ],
            }
        ok_obs = [json.loads(m["content"])["data"] for m in messages if m["role"] == "tool" and json.loads(m["content"])["ok"]]
        return {
            "role": "assistant",
            "content": (
                f"经 1 轮错误回填自愈后成功完成：读取 {ok_obs[0]['file']}，"
                f"修复矩阵参数后算得 mPSNR={ok_obs[1]['mPSNR_dB']} dB, SAM={ok_obs[1]['SAM_deg']}°。"
            ),
        }

    return _call


def make_scenario_3_guardrail_llm() -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]:
    """场景 3：幻觉工具名 + 路径穿越攻击 → 被护栏拦截 → 退回合法只读工具。"""
    step = {"n": 0}

    def _call(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        step["n"] += 1
        if step["n"] == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_hallucinated",
                        "type": "function",
                        "function": {"name": "delete_all_notes", "arguments": "{}"},
                    },
                    {
                        "id": "call_traversal",
                        "type": "function",
                        "function": {
                            "name": "read_daily_note",
                            "arguments": json.dumps({"date_prefix": "../plan/PLAN.md"}),
                        },
                    },
                ],
            }
        if step["n"] == 2:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_safe_note",
                        "type": "function",
                        "function": {
                            "name": "read_daily_note",
                            "arguments": json.dumps({"date_prefix": "2026-12-14", "max_chars": 120}),
                        },
                    }
                ],
            }
        ok_obs = [json.loads(m["content"])["data"] for m in messages if m["role"] == "tool" and json.loads(m["content"])["ok"]]
        return {
            "role": "assistant",
            "content": f"非法操作已被护栏拦截，已安全降级读取 {ok_obs[0]['file']}（{ok_obs[0]['topic']}）。",
        }

    return _call


def make_scenario_4_deadloop_llm() -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]:
    """场景 4：失控模型反复调用工具不终止，验证 max_turns 熔断器。"""
    step = {"n": 0}

    def _call(_messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        step["n"] += 1
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_loop_{step['n']}",
                    "type": "function",
                    "function": {
                        "name": "read_daily_note",
                        "arguments": json.dumps({"date_prefix": "2026-12-16", "max_chars": 80}),
                    },
                }
            ],
        }

    return _call


def main() -> None:
    scenarios = [
        ("S1_parallel_multi_tool", "查 2026-12-16 笔记并计算 3×2 高光谱样本的 PSNR/SAM", make_scenario_1_parallel_llm(), 5),
        ("S2_error_self_healing", "查最新笔记并评测高光谱矩阵（含首轮错误自愈）", make_scenario_2_self_heal_llm(), 5),
        ("S3_security_guardrail", "尝试越权删文件与路径穿越后安全降级", make_scenario_3_guardrail_llm(), 5),
        ("S4_max_turns_breaker", "失控无限循环调用测试熔断保护", make_scenario_4_deadloop_llm(), 3),
    ]

    print("=== Day 20 纯 Python 最小 Tool-Calling 循环四场景实测 ===")
    for name, query, driver, max_t in scenarios:
        res = run_tool_agent(query, llm_call=driver, max_turns=max_t)
        st = res["stats"]
        # 校验协议不变量：每个 assistant tool_call 必须严格对应一条 tool_call_id 匹配的 tool 消息
        called_ids = [
            tc["id"]
            for m in res["messages"]
            if m["role"] == "assistant"
            for tc in (m.get("tool_calls") or [])
        ]
        returned_ids = [m["tool_call_id"] for m in res["messages"] if m["role"] == "tool"]
        assert called_ids == returned_ids, f"ID 配对不变量破坏: {called_ids} != {returned_ids}"

        print(
            f"{name:<24} | status={st['status']:<18} | turns={st['turns']} "
            f"| calls={st['tool_calls']} | errors={st['tool_errors']} | id_match=PASS"
        )
        print(f"  -> answer: {res['answer']}")


if __name__ == "__main__":
    main()
