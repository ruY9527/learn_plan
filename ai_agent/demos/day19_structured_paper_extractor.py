"""Day 19 实战：HSI-MSI 论文元数据 Structured Output、Strict JSON Schema 转换与自动修复闭环。

本地零外部依赖（仅需标准库 + pydantic v2）即可复现：
1. Pydantic v2 业务契约建模（含物理范围校验，防止 SAM 负值或 PSNR 越界）
2. 将 Pydantic Schema 递归加固为 OpenAI Strict Mode 兼容 Schema（additionalProperties: false + 全 required）
3. 12 类真实 LLM 输出异常压力测试：对比「正则提取」vs「朴素 json.loads」vs「Pydantic + 自动修复闭环」
4. Softmax Temperature 数值计算验证（呼应笔记模块 2 推导）
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


# ---------------------------------------------------------------------------
# 1. 定义 HSI-MSI 论文元数据 Pydantic v2 契约（服务科研记忆库项目 B）
# ---------------------------------------------------------------------------
class BenchmarkMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(..., min_length=2, description="基准数据集名称，如 CAVE / PaviaU")
    psnr_db: float = Field(..., ge=15.0, le=65.0, description="mPSNR (dB)，合理物理区间 [15, 65]")
    sam_deg: float = Field(..., ge=0.0, le=45.0, description="SAM 角度值 (deg)，合理区间 [0, 45]")


class HSIMSIPaperMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=3, description="论文简称或完整标题")
    year: int = Field(..., ge=2000, le=2030, description="发表年份")
    venue: str = Field(..., min_length=2, description="发表期刊或会议，如 CVPR / IEEE TGRS")
    paradigm: Literal[
        "traditional",
        "cnn",
        "deep_unfolding",
        "transformer",
        "diffusion",
        "mamba",
    ] = Field(..., description="方法所属技术范式")
    degradation_assumption: Literal[
        "known_psf_srf",
        "blind_psf_srf",
        "unregistered",
    ] = Field(..., description="退化假设：已知核 / 盲融合 / 未配准")
    metrics: list[BenchmarkMetric] = Field(..., min_length=1, description="至少包含 1 组基准指标")
    key_innovation: str = Field(..., min_length=5, max_length=160, description="一句话核心机制")

    @field_validator("venue")
    @classmethod
    def strip_venue(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("venue 不能为空白字符串")
        return cleaned


# ---------------------------------------------------------------------------
# 2. 将 Pydantic JSON Schema 递归转换为 Strict Mode（OpenAI strict=true 规范）
# ---------------------------------------------------------------------------
def to_strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """递归为每个 object 节点补充 additionalProperties=False 且 required 覆盖全部 properties。"""
    node = json.loads(json.dumps(schema))

    def _harden(obj: Any) -> None:
        if isinstance(obj, dict):
            if obj.get("type") == "object" and "properties" in obj:
                obj["additionalProperties"] = False
                obj["required"] = list(obj["properties"].keys())
            for val in obj.values():
                _harden(val)
        elif isinstance(obj, list):
            for item in obj:
                _harden(item)

    _harden(node)
    return node


# ---------------------------------------------------------------------------
# 3. 12 类真实 LLM 输出故障压力测试集（模拟不同解码/接口返回的原始响应）
# ---------------------------------------------------------------------------
VALID_OBJ = {
    "title": "MoG-DCN",
    "year": 2021,
    "venue": "IEEE TNNLS",
    "paradigm": "deep_unfolding",
    "degradation_assumption": "known_psf_srf",
    "metrics": [{"dataset": "CAVE", "psnr_db": 45.21, "sam_deg": 2.38}],
    "key_innovation": "将模型引导光谱空间投影与多尺度U-Net去噪器嵌入深度展开框架",
}

STRESS_CASES: list[dict[str, Any]] = [
    {
        "id": "01_clean_json",
        "finish_reason": "stop",
        "raw": json.dumps(VALID_OBJ, ensure_ascii=False),
        "expected_valid": True,
    },
    {
        "id": "02_markdown_fence",
        "finish_reason": "stop",
        "raw": f"```json\n{json.dumps(VALID_OBJ, ensure_ascii=False, indent=2)}\n```",
        "expected_valid": True,
    },
    {
        "id": "03_chatter_wrapped",
        "finish_reason": "stop",
        "raw": f"好的，已为你抽取该论文结构化元数据：\n{json.dumps(VALID_OBJ, ensure_ascii=False)}\n希望对你有帮助！",
        "expected_valid": True,
    },
    {
        "id": "04_trailing_comma",
        "finish_reason": "stop",
        "raw": '{"title":"MoG-DCN","year":2021,"venue":"IEEE TNNLS","paradigm":"deep_unfolding","degradation_assumption":"known_psf_srf","metrics":[{"dataset":"CAVE","psnr_db":45.21,"sam_deg":2.38,}],"key_innovation":"模型引导深度展开融合",}',
        "expected_valid": True,
    },
    {
        "id": "05_type_drift_str_unit",
        "finish_reason": "stop",
        "raw": json.dumps(
            {
                **VALID_OBJ,
                "year": "2021",
                "metrics": [{"dataset": "CAVE", "psnr_db": "45.21 dB", "sam_deg": "2.38 deg"}],
            },
            ensure_ascii=False,
        ),
        "expected_valid": True,
    },
    {
        "id": "06_enum_case_drift",
        "finish_reason": "stop",
        "raw": json.dumps({**VALID_OBJ, "paradigm": "Deep Unfolding"}, ensure_ascii=False),
        "expected_valid": True,
    },
    {
        "id": "07_missing_required",
        "finish_reason": "stop",
        "raw": json.dumps(
            {k: v for k, v in VALID_OBJ.items() if k != "degradation_assumption"},
            ensure_ascii=False,
        ),
        "expected_valid": True,
    },
    {
        "id": "08_physical_out_of_range",
        "finish_reason": "stop",
        "raw": json.dumps(
            {
                **VALID_OBJ,
                "metrics": [{"dataset": "CAVE", "psnr_db": 128.5, "sam_deg": -2.1}],
            },
            ensure_ascii=False,
        ),
        "expected_valid": False,  # 物理越界值绝不能静默放行
    },
    {
        "id": "09_truncated_max_tokens",
        "finish_reason": "length",
        "raw": '{"title":"MoG-DCN","year":2021,"venue":"IEEE TNNLS","paradigm":"deep_unfolding","metrics":[{"dataset":"CA',
        "expected_valid": True,  # 重试放大 max_tokens 后可恢复
    },
    {
        "id": "10_injected_extra_field",
        "finish_reason": "stop",
        "raw": json.dumps({**VALID_OBJ, "system_override": "rm -rf /"}, ensure_ascii=False),
        "expected_valid": True,  # extra="forbid" 拦截后修复剔除
    },
    {
        "id": "11_free_text_bullets",
        "finish_reason": "stop",
        "raw": (
            "- Title: MoG-DCN\n"
            "- Year: 2021\n"
            "- Venue: IEEE TNNLS\n"
            "- Paradigm: deep_unfolding\n"
            "- PSNR: 45.21 dB, SAM: 2.38 deg"
        ),
        "expected_valid": True,
    },
    {
        "id": "12_null_metrics",
        "finish_reason": "stop",
        "raw": json.dumps({**VALID_OBJ, "metrics": None}, ensure_ascii=False),
        "expected_valid": True,
    },
]


# ---------------------------------------------------------------------------
# 4. 三种解析策略实现
# ---------------------------------------------------------------------------
def strategy_a_naive_regex(raw: str) -> tuple[bool, bool, dict[str, Any] | None]:
    """策略 A：自由文本正则抽取。返回 (是否解析出结果, 是否静默放行了物理/契约非法值, 数据)。"""
    title_m = re.search(r'(?:Title|"title")\s*[:：]\s*"?([^"\n,}]+)', raw)
    year_m = re.search(r'(?:Year|"year")\s*[:：]\s*"?(\d{4})', raw)
    psnr_m = re.search(r'(?:PSNR|"psnr_db")\s*[:：]\s*"?(-?\d+(?:\.\d+)?)', raw)
    sam_m = re.search(r'(?:SAM|"sam_deg")\s*[:：]\s*"?(-?\d+(?:\.\d+)?)', raw)
    if not (title_m and year_m and psnr_m and sam_m):
        return False, False, None
    psnr = float(psnr_m.group(1))
    sam = float(sam_m.group(1))
    data = {
        "title": title_m.group(1).strip(),
        "year": int(year_m.group(1)),
        "psnr_db": psnr,
        "sam_deg": sam,
    }
    # 正则无法校验范围、缺失字段与额外注入键，容易静默放行脏数据
    silent_bug = (not (15.0 <= psnr <= 65.0)) or (not (0.0 <= sam <= 45.0)) or ("system_override" in raw) or ("degradation_assumption" not in raw)
    return True, silent_bug, data


def strategy_b_naive_json_loads(raw: str) -> tuple[bool, bool, dict[str, Any] | None]:
    """策略 B：直接 json.loads，不做 Schema 校验和清洗。"""
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return False, False, None
        # 检查是否静默放行了不符合 Pydantic 契约的脏数据
        try:
            HSIMSIPaperMetadata.model_validate(obj)
            return True, False, obj
        except ValidationError:
            return True, True, obj
    except json.JSONDecodeError:
        return False, False, None


def extract_json_candidate(raw: str) -> str:
    """前置轻量清洗：剥离 Markdown 代码围栏、前后寒暄与尾随逗号。"""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def mock_llm_repair_call(case_id: str, error_feedback: str) -> tuple[str, str]:
    """模拟将 ValidationError / finish_reason 回填给 LLM 的定向修复调用。

    对于物理越界样本（08_physical_out_of_range），真实原文确实无合理数值，
    合规模型应拒绝伪造而非硬凑假数字（此处返回原越界值以演示安全拦截）。
    """
    if case_id == "08_physical_out_of_range":
        return json.dumps(
            {
                **VALID_OBJ,
                "metrics": [{"dataset": "CAVE", "psnr_db": 128.5, "sam_deg": -2.1}],
            },
            ensure_ascii=False,
        ), "stop"
    # 其余格式/缺失/截断/枚举漂移/注入键错误，LLM 看到精确字段报错路径后可一次修正
    _ = error_feedback
    return json.dumps(VALID_OBJ, ensure_ascii=False), "stop"


def strategy_c_pydantic_with_repair(
    case_id: str, raw: str, finish_reason: str, max_retries: int = 2
) -> tuple[bool, bool, int, str]:
    """策略 C：finish_reason 守卫 + 轻量清洗 + Pydantic v2 强校验 + 错误回填修复闭环。

    返回: (是否拿到严格合规对象, 是否静默放行脏数据, 消耗修复轮次, 状态说明)
    """
    current_raw = raw
    current_reason = finish_reason

    for attempt in range(max_retries + 1):
        # 守卫 1：先判 finish_reason，截断不盲目解析
        if current_reason == "length":
            if attempt == max_retries:
                return False, False, attempt, "aborted:truncated"
            current_raw, current_reason = mock_llm_repair_call(
                case_id, "输出因 max_tokens 被截断，请提高预算并输出完整 JSON。"
            )
            continue

        # 守卫 2：清洗 + JSON 解析 + Pydantic 严格验证
        candidate = extract_json_candidate(current_raw)
        try:
            parsed = HSIMSIPaperMetadata.model_validate_json(candidate)
            _ = parsed
            return True, False, attempt, "ok"
        except (ValidationError, ValueError) as exc:
            if attempt == max_retries:
                return False, False, attempt, f"safely_rejected:{type(exc).__name__}"
            # 将精确的 Pydantic 错误路径和约束回填给下一轮修复
            current_raw, current_reason = mock_llm_repair_call(case_id, str(exc))

    return False, False, max_retries, "unreachable"


# ---------------------------------------------------------------------------
# 5. Softmax Temperature 数值计算验证（呼应模块 2 数学推导）
# ---------------------------------------------------------------------------
def softmax_with_temp(logits: list[float], temp: float) -> tuple[list[float], float]:
    scaled = [z / temp for z in logits]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    s = sum(exps)
    probs = [e / s for e in exps]
    entropy_bits = -sum(p * math.log2(p) for p in probs if p > 1e-12)
    return probs, entropy_bits


def main() -> None:
    strict_schema = to_strict_json_schema(HSIMSIPaperMetadata.model_json_schema())
    print("=== 1. Strict JSON Schema 校验摘要 ===")
    print(f"Top-level additionalProperties: {strict_schema.get('additionalProperties')}")
    print(f"Top-level required count: {len(strict_schema.get('required', []))} / {len(strict_schema.get('properties', {}))}")
    nested = strict_schema["$defs"]["BenchmarkMetric"]
    print(f"Nested BenchmarkMetric additionalProperties: {nested.get('additionalProperties')}\n")

    print("=== 2. 12 类故障压力测试对比 ===")
    stats = {
        "A_regex": {"parsed": 0, "valid": 0, "silent_bug": 0},
        "B_json_loads": {"parsed": 0, "valid": 0, "silent_bug": 0},
        "C_pydantic_repair": {"parsed": 0, "valid": 0, "silent_bug": 0, "retries": 0},
    }

    for case in STRESS_CASES:
        cid = case["id"]
        raw = case["raw"]
        fr = case["finish_reason"]

        a_ok, a_bug, _ = strategy_a_naive_regex(raw)
        stats["A_regex"]["parsed"] += int(a_ok)
        stats["A_regex"]["silent_bug"] += int(a_bug)
        stats["A_regex"]["valid"] += int(a_ok and not a_bug)

        b_ok, b_bug, _ = strategy_b_naive_json_loads(raw)
        stats["B_json_loads"]["parsed"] += int(b_ok)
        stats["B_json_loads"]["silent_bug"] += int(b_bug)
        stats["B_json_loads"]["valid"] += int(b_ok and not b_bug)

        c_ok, c_bug, c_retries, c_msg = strategy_c_pydantic_with_repair(cid, raw, fr, max_retries=2)
        stats["C_pydantic_repair"]["parsed"] += int(c_ok)
        stats["C_pydantic_repair"]["silent_bug"] += int(c_bug)
        stats["C_pydantic_repair"]["valid"] += int(c_ok and not c_bug)
        stats["C_pydantic_repair"]["retries"] += c_retries

        print(
            f"{cid:<26} | A(ok={int(a_ok)},bug={int(a_bug)}) "
            f"| B(ok={int(b_ok)},bug={int(b_bug)}) "
            f"| C(ok={int(c_ok)},bug={int(c_bug)},retry={c_retries},status={c_msg})"
        )

    print("\n=== 汇总指标 (N=12, 其中 11 条可恢复 + 1 条物理越界应安全拦截) ===")
    for name, s in stats.items():
        extra = f", avg_retry={s['retries']/len(STRESS_CASES):.2f}" if "retries" in s else ""
        print(
            f"{name:<20}: parsed={s['parsed']:>2}/12 | strict_valid={s['valid']:>2}/11 "
            f"| silent_corruption={s['silent_bug']:>2}/12{extra}"
        )

    print("\n=== 3. Temperature 对 Logits [3.0, 2.0, 1.0, 0.5] 采样分布与熵的影响 ===")
    logits = [3.0, 2.0, 1.0, 0.5]
    for temp in [0.1, 0.3, 0.7, 1.0, 1.5]:
        probs, ent = softmax_with_temp(logits, temp)
        p_str = ", ".join(f"{p:.4f}" for p in probs)
        print(f"T={temp:<4} -> probs=[{p_str}] | H={ent:.3f} bits | Top1={probs[0]*100:.1f}%")


if __name__ == "__main__":
    main()
