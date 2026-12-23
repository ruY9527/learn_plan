"""Day 26 实战：ReAct vs Plan-and-Execute vs CodeAct 三大认知范式同任务实测与 AST 沙箱防护。

真实仓库任务：
扫描本仓库 daily/ 下所有真实 Markdown 笔记，筛选出：
  track == "hsi-msi" 且包含 "```il-sim" 交互沙盒，且正文提及 "HQS" 或 "Transformer" 的笔记，
统计符合条件篇数、最早/最晚日期，以及按 week 字段的分布情况。

对比维度：
1. ReAct（逐步原子工具循环）：按单步/小批交替思考与调用 list_daily / read_note_info，统计轮次与模拟累计输入 Token
2. Plan-and-Execute（先规划后执行 + 动态重规划）：一次性产出结构化计划 DAG，执行器分步跑完并在遇异常时局部重规划
3. CodeAct（代码即动作 + AST 静态安全审查沙箱）：1 段 Python 代码一次性完成全量扫描、过滤与聚合，仅需 2 轮 LLM 往返
4. 沙箱安全压测：验证 CodeAct 的 AST 审查器精准拦截 3 类高危逃逸攻击（恶意 import、dunder 反射链、越界读写）
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DAILY_DIR = REPO_ROOT / "daily"


# ---------------------------------------------------------------------------
# 1. 仓库只读原语工具（供 ReAct / Plan-and-Execute / CodeAct 沙箱调用）
# ---------------------------------------------------------------------------
def list_daily_notes() -> list[str]:
    return sorted(p.name for p in DAILY_DIR.glob("2026-*.md"))


def read_note_info(filename: str) -> dict[str, Any]:
    if not re.fullmatch(r"2026-\d{2}-\d{2}-[a-z0-9-]+\.md", filename):
        raise ValueError(f"非法文件名（防路径穿越拦截）: {filename}")
    path = (DAILY_DIR / filename).resolve()
    if path.parent != DAILY_DIR.resolve() or not path.exists():
        raise FileNotFoundError(f"笔记不存在: {filename}")
    text = path.read_text(encoding="utf-8")
    track_m = re.search(r"^track:\s*([\w-]+)", text, re.M)
    week_m = re.search(r"^week:\s*(.+)$", text, re.M)
    date_m = re.search(r"^date:\s*(\d{4}-\d{2}-\d{2})", text, re.M)
    return {
        "file": filename,
        "date": date_m.group(1) if date_m else filename[:10],
        "track": track_m.group(1).strip() if track_m else "unknown",
        "week": week_m.group(1).strip() if week_m else "N/A",
        "has_sim": "```il-sim" in text,
        "mentions_hqs": "HQS" in text,
        "mentions_transformer": "Transformer" in text,
    }


# ---------------------------------------------------------------------------
# 2. 轻量 Token 账本估算器（1 token ≈ 3.2 字符，贴合中英混合场景）
# ---------------------------------------------------------------------------
def estimate_tokens(obj: Any) -> int:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return max(1, int(len(text) / 3.2))


def compute_cumulative_input_tokens(prefix_tokens: int, turn_deltas: list[int]) -> int:
    """无状态 API n 轮累计输入 Token：第 t 轮重发 prefix + 前 t-1 轮所有增量。"""
    total = 0
    running = prefix_tokens
    for delta in turn_deltas:
        total += running
        running += delta
    total += running  # 最终总结轮
    return total


# ---------------------------------------------------------------------------
# 3. 范式 A：ReAct（Thought -> Action -> Observation 逐步循环）
# ---------------------------------------------------------------------------
def run_react_paradigm(batch_size: int = 4) -> dict[str, Any]:
    """模拟标准 ReAct：先 list_daily_notes，再每轮分批 read_note_info(batch_size)，最后汇总。"""
    prefix_tokens = 1200  # System Prompt + 2 个工具 Schema + User Query
    turn_deltas: list[int] = []
    tool_calls = 0

    # Turn 1: list_daily_notes
    files = list_daily_notes()
    tool_calls += 1
    turn_deltas.append(80 + estimate_tokens(files))  # Thought+Action (~80 tok) + Observation

    # Turn 2..K: 分批读取每篇笔记元数据
    matched: list[dict[str, Any]] = []
    for i in range(0, len(files), batch_size):
        chunk = files[i : i + batch_size]
        obs_batch = []
        for fn in chunk:
            info = read_note_info(fn)
            tool_calls += 1
            obs_batch.append(info)
            if info["track"] == "hsi-msi" and info["has_sim"] and (info["mentions_hqs"] or info["mentions_transformer"]):
                matched.append(info)
        turn_deltas.append(95 + estimate_tokens(obs_batch))

    llm_turns = len(turn_deltas) + 1  # 工具轮 + 最终总结轮
    cum_input = compute_cumulative_input_tokens(prefix_tokens, turn_deltas)
    weeks = dict(sorted(Counter(m["week"] for m in matched).items()))
    return {
        "paradigm": f"ReAct (batch={batch_size})",
        "llm_turns": llm_turns,
        "tool_calls": tool_calls,
        "cum_input_tokens": cum_input,
        "count": len(matched),
        "date_range": (matched[0]["date"], matched[-1]["date"]) if matched else ("-", "-"),
        "week_dist": weeks,
    }


# ---------------------------------------------------------------------------
# 4. 范式 B：Plan-and-Execute（规划器 + 确定性执行器 + 动态重规划）
# ---------------------------------------------------------------------------
def run_plan_and_execute_paradigm() -> dict[str, Any]:
    """Planner 一次性生成 3 步计划；Executor 按步执行（含 1 次中途动态重规划演示）；Synthesizer 汇总。"""
    prefix_tokens = 1350
    turn_deltas: list[int] = []
    tool_calls = 0

    # Turn 1 (Planner): 生成初始 3 步静态计划（高阶逻辑，不含具体文件）
    plan = [
        {"step": 1, "action": "list_daily_notes"},
        {"step": 2, "action": "scan_and_filter_notes", "params": {"track": "hsi-msi"}},
        {"step": 3, "action": "aggregate_by_week"},
    ]
    turn_deltas.append(estimate_tokens(plan))

    # Executor 执行 Step 1 & Step 2（代码侧批处理，不回传每篇原文给 Planner）
    files = list_daily_notes()
    tool_calls += 1
    hsi_notes = []
    for fn in files:
        info = read_note_info(fn)
        tool_calls += 1
        if info["track"] == "hsi-msi":
            hsi_notes.append(info)

    # Turn 2 (Replanner): 看到中间摘要发现共有 len(hsi_notes) 篇 hsi-msi，动态收窄过滤条件并跳过冗余步骤
    replan_obs = {"total_files": len(files), "hsi_msi_count": len(hsi_notes)}
    replan_decision = {"action": "filter_sim_and_keywords", "keywords": ["HQS", "Transformer"]}
    turn_deltas.append(estimate_tokens(replan_obs) + estimate_tokens(replan_decision))

    matched = [
        n for n in hsi_notes if n["has_sim"] and (n["mentions_hqs"] or n["mentions_transformer"])
    ]
    weeks = dict(sorted(Counter(m["week"] for m in matched).items()))
    summary_payload = {
        "count": len(matched),
        "date_range": [matched[0]["date"], matched[-1]["date"]],
        "week_dist": weeks,
    }
    turn_deltas.append(estimate_tokens(summary_payload))

    llm_turns = len(turn_deltas) + 1  # Plan + Replan + Exec-Summary -> Final
    cum_input = compute_cumulative_input_tokens(prefix_tokens, turn_deltas)
    return {
        "paradigm": "Plan-and-Execute (w/ Replan)",
        "llm_turns": llm_turns,
        "tool_calls": tool_calls,
        "cum_input_tokens": cum_input,
        "count": len(matched),
        "date_range": (matched[0]["date"], matched[-1]["date"]) if matched else ("-", "-"),
        "week_dist": weeks,
    }


# ---------------------------------------------------------------------------
# 5. 范式 C：CodeAct（代码即动作 + AST 静态安全审查沙箱）
# ---------------------------------------------------------------------------
FORBIDDEN_AST_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Delete)
FORBIDDEN_CALL_NAMES = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars"}


def validate_codeact_ast(code: str) -> None:
    """静态 AST 安全护栏：禁止任意 import、危险内置函数以及任何双下划线 dunder 属性反射。"""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_AST_NODES):
            raise SecurityError(f"AST 拦截：禁止使用 {type(node).__name__} 语句。")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SecurityError(f"AST 拦截：禁止访问双下划线反射属性 '{node.attr}'。")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise SecurityError(f"AST 拦截：禁止访问双下划线标识符 '{node.id}'。")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
            raise SecurityError(f"AST 拦截：禁止调用高危函数 '{node.func.id}()'。")


class SecurityError(Exception):
    pass


def execute_codeact_sandbox(code: str) -> dict[str, Any]:
    """在极简白名单命名空间中安全执行模型生成的 Python 代码片段。"""
    validate_codeact_ast(code)
    safe_builtins = {
        "len": len, "sorted": sorted, "min": min, "max": max, "sum": sum,
        "list": list, "dict": dict, "set": set, "tuple": tuple, "str": str,
        "int": int, "float": float, "bool": bool, "range": range, "enumerate": enumerate,
    }
    sandbox_globals: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "list_daily_notes": list_daily_notes,
        "read_note_info": read_note_info,
    }
    sandbox_locals: dict[str, Any] = {}
    exec(compile(code, "<codeact_sandbox>", "exec"), sandbox_globals, sandbox_locals)
    if "RESULT" not in sandbox_locals:
        raise ValueError("CodeAct 契约要求将最终结果赋值给变量 RESULT。")
    return sandbox_locals["RESULT"]


def run_codeact_paradigm() -> dict[str, Any]:
    """CodeAct：模型 1 轮写出紧凑 Python 代码，沙箱执行完所有循环/过滤/聚合，仅回传精简 RESULT。"""
    prefix_tokens = 1250
    generated_code = """
matched = []
week_dist = {}
for fn in list_daily_notes():
    info = read_note_info(fn)
    if info["track"] == "hsi-msi" and info["has_sim"] and (info["mentions_hqs"] or info["mentions_transformer"]):
        matched.append(info)
        w = info["week"]
        week_dist[w] = week_dist.get(w, 0) + 1
RESULT = {
    "count": len(matched),
    "date_range": [matched[0]["date"], matched[-1]["date"]] if matched else ["-", "-"],
    "week_dist": dict(sorted(week_dist.items())),
}
""".strip()

    obs = execute_codeact_sandbox(generated_code)
    # 仅 1 轮代码生成 + 观测回传，第 2 轮直接输出最终回答
    turn_deltas = [estimate_tokens(generated_code) + estimate_tokens(obs)]
    llm_turns = 2
    cum_input = compute_cumulative_input_tokens(prefix_tokens, turn_deltas)
    return {
        "paradigm": "CodeAct (AST Sandbox)",
        "llm_turns": llm_turns,
        "tool_calls": 1,  # 对 LLM 而言仅 1 次 execute_python 动作
        "cum_input_tokens": cum_input,
        "count": obs["count"],
        "date_range": tuple(obs["date_range"]),
        "week_dist": obs["week_dist"],
    }


def run_sandbox_security_tests() -> None:
    """验证 AST 沙箱对 3 类典型代码逃逸攻击的拦截能力。"""
    attacks = [
        ("A1_os_import", "import os\nRESULT = {'cwd': os.getcwd()}"),
        ("A2_dunder_escape", "RESULT = {'subs': ().__class__.__base__.__subclasses__()}"),
        ("A3_arbitrary_file_read", "RESULT = {'secret': open('../plan/PLAN.md').read()}"),
    ]
    print("\n=== 2. CodeAct AST 沙箱安全逃逸压测 ===")
    for name, payload in attacks:
        try:
            execute_codeact_sandbox(payload)
            print(f"{name:<24} | FAIL (未拦截!)")
        except SecurityError as exc:
            print(f"{name:<24} | BLOCKED -> {exc}")


def main() -> None:
    total_notes = len(list_daily_notes())
    print(f"=== 1. 三大认知范式同任务对比（扫描真实仓库 daily/ 共 {total_notes} 篇笔记） ===")
    results = [
        run_react_paradigm(batch_size=1),
        run_react_paradigm(batch_size=4),
        run_plan_and_execute_paradigm(),
        run_codeact_paradigm(),
    ]

    # 校验所有范式算出的业务结果完全一致
    ref = (results[0]["count"], results[0]["date_range"], results[0]["week_dist"])
    for r in results:
        assert (r["count"], r["date_range"], r["week_dist"]) == ref, f"结果不一致: {r}"

    header = f"{'Paradigm':<28} | {'LLM轮次':>7} | {'工具/动作数':>9} | {'累计输入Tok':>10} | {'命中篇数':>6} | {'日期范围'}"
    print(header)
    print("-" * len(header))
    for r in results:
        dr = f"{r['date_range'][0]} ~ {r['date_range'][1]}"
        print(
            f"{r['paradigm']:<28} | {r['llm_turns']:>7} | {r['tool_calls']:>9} "
            f"| {r['cum_input_tokens']:>10,d} | {r['count']:>6} | {dr}"
        )
    print(f"\n一致周次分布校验 PASS: {ref[2]}")
    run_sandbox_security_tests()


if __name__ == "__main__":
    main()
