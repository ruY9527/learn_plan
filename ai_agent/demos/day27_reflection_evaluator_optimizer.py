"""Day 27 Demo: 双层 Reflection（硬规则校验 + 软 Rubric 评审）与 Evaluator-Optimizer 闭环.

零第三方依赖，纯 Python 复现 BaoyLab 笔记生成自检节点：
1. 硬规则校验（Rule Gate）：Frontmatter 摘要长度、4 节骨架、$$ 成对、il-sim/il-quiz JSON 与禁用语法、il-fold 空行、旧锚点；
2. 软评审打分（Rubric Judge，本地确定性模拟 LLM-as-a-Judge）：类比直觉、公式推导、具体实例、❌/✅ 避坑；
3. 四重终止护栏：达标早停、max_rounds 上限、收益平台期早停（min_delta）、最优版本回滚（Best-so-far）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable


FORBIDDEN_SIM_RE = re.compile(r"Math\.|\*\*|\|\||&&|\?:")


@dataclass
class EvalResult:
    hard_errors: list[str]
    soft_score: int
    breakdown: dict[str, int]

    @property
    def passed_hard(self) -> bool:
        return len(self.hard_errors) == 0


def estimate_tokens(text: str) -> int:
    """粗略估算中英混合 Token（仅供本地对照演示，非具体 tokenizer 实测）。"""
    return max(1, round(len(text) / 1.8))


def rule_check(md: str) -> list[str]:
    """第 1 层：确定性硬规则校验（零幻觉、零成本）。"""
    errors: list[str] = []

    fm_match = re.match(r"^---\r?\n([\s\S]*?)\r?\n---", md)
    if not fm_match:
        errors.append("缺少 Frontmatter 块")
    else:
        fm = fm_match.group(1)
        m_sum = re.search(r"^summary:\s*(.+)$", fm, flags=re.MULTILINE)
        if not m_sum:
            errors.append("Frontmatter 缺少 summary 字段")
        elif len(m_sum.group(1).strip()) > 60:
            errors.append(f"summary 超出 60 字（当前 {len(m_sum.group(1).strip())} 字）")

    for h in ("## 1. 核心知识精讲", "## 2. 费曼复盘", "## 3. 今日知识卡片预览", "## 4. 今日总结与思考"):
        if h not in md:
            errors.append(f"缺少顶层章节：{h}")

    if re.search(r"\]\([^)]*#21-", md):
        errors.append("存在已废弃的旧锚点链接 #21-")

    if md.count("$$") % 2 != 0:
        errors.append("块级公式 $$ 未成对闭合")

    if re.search(r"<summary>[^<]*</summary>\r?\n[^\r\n]", md):
        errors.append("<summary> 标签后缺少空行")
    if re.search(r"[^\r\n]\r?\n</details>", md):
        errors.append("</details> 标签前缺少空行")

    for kind in ("il-sim", "il-quiz"):
        for m in re.finditer(rf"```{kind}\r?\n([\s\S]*?)\r?\n```", md):
            raw = m.group(1)
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{kind} JSON 解析失败：{exc.msg}")
                continue
            if kind == "il-sim":
                exprs = [x.get("expr", "") for x in obj.get("metrics", [])]
                exprs += [x.get("expr", "") for x in obj.get("chart", {}).get("series", [])]
                exprs += [x.get("when", "") for x in obj.get("insights", [])]
                for e in exprs:
                    if FORBIDDEN_SIM_RE.search(e):
                        errors.append(f"il-sim 表达式含禁用语法：{e}")

    return errors


def soft_rubric_score(md: str) -> tuple[int, dict[str, int]]:
    """第 2 层：确定性 Rubric 软评审模拟（满分 100，4 个正交维度）。"""
    analogy = 25 if ("类比" in md or "大白话" in md) else 10
    derivation = 25 if ("$$" in md and md.count("$$") >= 2 and "推导" in md) else 12
    example = 25 if ("手算" in md or "示例" in md or "实测" in md) else 10
    antipattern = 25 if ("❌" in md and "✅" in md) else 8
    breakdown = {
        "直觉类比": analogy,
        "严谨推导": derivation,
        "具体实例": example,
        "避坑对照": antipattern,
    }
    return sum(breakdown.values()), breakdown


def evaluate_note(md: str) -> EvalResult:
    hard_errors = rule_check(md)
    soft_score, breakdown = soft_rubric_score(md)
    return EvalResult(hard_errors=hard_errors, soft_score=soft_score, breakdown=breakdown)


def reflection_loop(
    name: str,
    drafts: list[str],
    max_rounds: int = 4,
    target_score: int = 85,
    min_delta: int = 5,
    evaluator: Callable[[str], EvalResult] = evaluate_note,
) -> dict:
    """运行带四重护栏的 Evaluator-Optimizer 反思循环。"""
    history = []
    best_round = -1
    best_key = (-1, -1)  # (passed_hard, soft_score)
    total_tokens = 0
    stop_reason = "达到最大轮次上限 max_rounds"

    for r in range(min(max_rounds, len(drafts))):
        text = drafts[r]
        ev = evaluator(text)
        total_tokens += estimate_tokens(text) + 120  # 估算评审 Prompt 开销
        prev_score = history[-1]["score"] if history else None
        delta = None if prev_score is None else ev.soft_score - prev_score

        key = (1 if ev.passed_hard else 0, ev.soft_score)
        if key > best_key:
            best_key = key
            best_round = r

        history.append({
            "round": r,
            "hard_errs": len(ev.hard_errors),
            "hard_msgs": ev.hard_errors,
            "score": ev.soft_score,
            "delta": delta,
            "tokens_cum": total_tokens,
        })

        # 终止条件 1：硬规则清零且软分达标
        if ev.passed_hard and ev.soft_score >= target_score:
            stop_reason = f"硬规则通过且软分 {ev.soft_score} >= {target_score}（达标早停）"
            break

        # 终止条件 2：连续改进幅度低于 min_delta（平台期早停）
        if delta is not None and ev.passed_hard and 0 <= delta < min_delta:
            stop_reason = f"收益进入平台期（Δ={delta} < {min_delta}），早停省 Token"
            break

    return {
        "name": name,
        "rounds_run": len(history),
        "best_round": best_round,
        "best_hard_pass": best_key[0] == 1,
        "best_score": best_key[1],
        "total_tokens_est": total_tokens,
        "stop_reason": stop_reason,
        "history": history,
    }


def make_scenarios() -> list[tuple[str, list[str]]]:
    draft_v0 = """---
date: 2026-12-24
summary: 这是一段故意写得特别特别特别特别特别特别特别特别特别特别特别特别特别特别特别特别特别特别长超过六十个字的摘要字段用于测试硬校验拦截
---
# 2026-12-24｜今日学习记录
## 1. 核心知识精讲
简短介绍 Reflection。
$$ E = mc^2
```il-sim
{"metrics":[{"label":"x","expr":"Math.pow(2, x)"}]}
```
<details class="il-fold">
<summary>折叠测试</summary>
缺少空行
</details>
## 2. 费曼复盘
## 3. 今日知识卡片预览
"""

    draft_v1 = """---
date: 2026-12-24
summary: 双层 Reflection：硬规则校验 + 软 Rubric 评审与四重终止护栏。
---
# 2026-12-24｜今日学习记录
## 1. 核心知识精讲
用生活大白话类比：写作时的拼写检查器和资深编辑。
核心公式推导：
$$
S(t) = S_0 + \\sum_{i=1}^t \\Delta_i
$$
```il-sim
{"metrics":[{"label":"x","expr":"2^x"}]}
```
<details class="il-fold">
<summary>折叠测试</summary>

已补齐空行

</details>
## 2. 费曼复盘
## 3. 今日知识卡片预览
## 4. 今日总结与思考
"""

    draft_v2 = draft_v1 + "\n补充微型数值手算示例：\n- ❌ 无终止上限导致无限重写\n- ✅ 硬规则 + 平台期早停 + 最优回滚\n"

    # Case B: 第 1 轮达标前突然退化，破坏 JSON 且丢失避坑例
    draft_regressed = draft_v1.replace("2^x", "2**x").replace("推导", "")

    # Case C: 合法但停留在 75 分无实质增量
    draft_plateau = """---
date: 2026-12-24
summary: 双层 Reflection 机制简明介绍与工程护栏。
---
# 2026-12-24｜今日学习记录
## 1. 核心知识精讲
大白话类比：先检查拼写再看逻辑。
$$
R = 1 - \\epsilon
$$
补充一个示例说明。
## 2. 费曼复盘
## 3. 今日知识卡片预览
## 4. 今日总结与思考
"""

    return [
        ("场景 A：正常精修达标", [draft_v0, draft_v1, draft_v2]),
        ("场景 B：改写退化触发回滚", [draft_v0, draft_v1, draft_regressed]),
        ("场景 C：收益平台期早停", [draft_plateau, draft_plateau, draft_plateau]),
    ]


def main() -> None:
    print("=== Day 27 双层 Reflection / Evaluator-Optimizer 本地实测 ===")
    for name, drafts in make_scenarios():
        res = reflection_loop(name, drafts, max_rounds=4, target_score=85, min_delta=5)
        print(f"\n[{res['name']}]")
        print(f"  运行轮次: {res['rounds_run']} | 最优版本: Round {res['best_round']} (hard_pass={res['best_hard_pass']}, score={res['best_score']}/100) | 估算总Token: {res['total_tokens_est']}")
        print(f"  停止原因: {res['stop_reason']}")
        for h in res["history"]:
            d = "—" if h["delta"] is None else f"{h['delta']:+d}"
            print(f"    Round {h['round']}: hard_errs={h['hard_errs']}, score={h['score']}, Δ={d}, cum_tok≈{h['tokens_cum']}")
            for msg in h["hard_msgs"]:
                print(f"      - {msg}")


if __name__ == "__main__":
    main()
