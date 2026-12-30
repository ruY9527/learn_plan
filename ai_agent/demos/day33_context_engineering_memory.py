"""Day 33 Demo: Context Engineering（Prompt Caching 成本仿真 + 大返回外存引用 + CoALA 分层记忆）.

零第三方依赖，纯 Python 复现 BaoyLab HSI-MSI 科研助手在 12 轮 Agent 循环中的上下文治理：
1. 精确前缀匹配 KV-Cache 仿真（模拟 Anthropic 1.25x 写入 / 0.10x 命中 / 1.00x 未缓存计费）；
2. 对照 4 种工程策略：
   - A. 朴素全量堆叠（无缓存）
   - B. 系统提示词含动态时间戳（缓存全穿透，反贵 25%）
   - C. 每轮滑动窗口改写头部（频繁破缓存）
   - D. 静态前缀 + 大返回即时写盘外存引用 + 水位线分段压缩（高命中 + 防 Context Rot）
3. CoALA 分层记忆（Working / Semantic / Episodic）作用域隔离、版本取代与压缩无损回归断言。
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TurnEvent:
    turn: int
    user_tokens: int
    tool_name: str
    raw_tool_tokens: int
    compact_tool_tokens: int
    assistant_tokens: int
    critical_fact: str


def build_hsi_research_workload() -> list[TurnEvent]:
    """构造 12 轮贴合 BaoyLab HSI-MSI 消融分析场景的真实感 Agent 负载."""
    return [
        TurnEvent(1, 140, "read_plan", 420, 180, 150, "目标:复核Day32消融并定位SE崩塌"),
        TurnEvent(2, 90, "list_experiments", 310, 140, 130, "基线M0 mPSNR=31.88±0.41 dB"),
        TurnEvent(3, 80, "read_raw_train_log", 3600, 220, 190, "M3朴素SE崩塌至28.43±2.48 dB"),
        TurnEvent(4, 95, "inspect_model_code", 680, 190, 170, "SEBlock用Sigmoid初值0.5"),
        TurnEvent(5, 85, "run_grad_probe", 540, 170, 160, "4层串联初值衰减0.5^4=0.0625"),
        TurnEvent(6, 90, "propose_patch", 320, 160, 180, "改StableSE:1+0.5*tanh零初始化"),
        TurnEvent(7, 80, "run_3seed_ablation", 4200, 240, 200, "F2恢复至31.62±0.28 dB(方差缩8.9x)"),
        TurnEvent(8, 95, "export_vis_metrics", 720, 180, 150, "shared_vmax统一热力图色阶"),
        TurnEvent(9, 85, "check_sam_variance", 480, 160, 140, "CosSAM将SAM方差压至±0.0288度"),
        TurnEvent(10, 90, "dump_bandwise_csv", 3400, 210, 170, "31波段MAE完整矩阵已落盘"),
        TurnEvent(11, 100, "check_repo_gate", 360, 150, 140, "约束:禁止自动git push发布"),
        TurnEvent(12, 110, "draft_ablation_summary", 280, 140, 210, "输出可复现消融报告与引用路径"),
    ]


def common_prefix_tokens(prev_blocks: list[tuple[str, int]], curr_blocks: list[tuple[str, int]]) -> int:
    """精确前缀匹配：首个不同块即触发下游 KV-Cache 全部失效."""
    matched = 0
    for (k1, t1), (k2, t2) in zip(prev_blocks, curr_blocks):
        if k1 == k2 and t1 == t2:
            matched += t1
        else:
            break
    return matched


@dataclass
class SimReport:
    name: str
    total_input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    uncached_tokens: int
    peak_context_tokens: int
    effective_cost_units: float  # 以 1000 个标准输入 token = 1.0 单位计
    compactions: int
    signal_ratio: float          # 末轮有效信号占比（无噪声比例）

    @property
    def hit_rate(self) -> float:
        return (self.cache_read_tokens / self.total_input_tokens) if self.total_input_tokens else 0.0


def simulate_strategy(
    mode: str,
    workload: list[TurnEvent],
    static_prefix_tokens: int = 2400,
    write_mult: float = 1.25,
    read_mult: float = 0.10,
    watermark: int = 6200,
) -> SimReport:
    """仿真 4 种上下文治理策略的精确前缀缓存与成本曲线."""
    prev_blocks: list[tuple[str, int]] = []
    history_blocks: list[tuple[str, int]] = []
    total_in = cache_read = cache_write = uncached = 0
    peak_ctx = 0
    compactions = 0
    raw_noise_in_ctx = 0

    for ev in workload:
        # 1. 构造前缀（tools + system）
        if mode == "B_dynamic_prefix":
            # 反例：在 System Prompt 头部注入每轮变化的毫秒时间戳
            prefix = [(f"sys_ts_{ev.turn}", static_prefix_tokens)]
        else:
            prefix = [("static_tools_and_system", static_prefix_tokens)]

        # 2. 构造本轮新增消息块
        if mode == "D_context_engineered" and ev.raw_tool_tokens > 400:
            # 超过 400 tokens 的大工具返回在写入上下文前即卸载到外存，仅保留句柄+结构化摘要
            tool_tok = ev.compact_tool_tokens
            noise_added = 0
        else:
            tool_tok = ev.raw_tool_tokens
            noise_added = max(0, ev.raw_tool_tokens - ev.compact_tool_tokens)

        turn_block = (f"turn_{ev.turn}_u{ev.user_tokens}_t{tool_tok}", ev.user_tokens + tool_tok + ev.assistant_tokens)

        # 3. 历史窗口维护策略
        if mode == "C_naive_sliding_window":
            history_blocks.append(turn_block)
            if len(history_blocks) > 4:
                history_blocks = history_blocks[-4:]  # 每轮头部弹出，破坏前序缓存前缀
        elif mode == "D_context_engineered":
            tentative = sum(t for _, t in prefix) + sum(t for _, t in history_blocks) + turn_block[1]
            if tentative > watermark and len(history_blocks) > 3:
                # 仅在跨越水位线时执行低频检查点压缩：归档旧历史 -> 锚点摘要 + 保留最近 2 轮
                compactions += 1
                history_blocks = [(f"checkpoint_summary_v{compactions}", 420)] + history_blocks[-2:]
                raw_noise_in_ctx = 0
            history_blocks.append(turn_block)
        else:
            history_blocks.append(turn_block)

        raw_noise_in_ctx += noise_added
        curr_blocks = prefix + history_blocks
        ctx_tokens = sum(t for _, t in curr_blocks)
        peak_ctx = max(peak_ctx, ctx_tokens)
        total_in += ctx_tokens

        # 4. 计费结算（以 1k input tokens = 1.0 成本单位）
        if mode == "A_naive_no_cache":
            uncached += ctx_tokens
        else:
            hit = common_prefix_tokens(prev_blocks, curr_blocks)
            miss = ctx_tokens - hit
            cache_read += hit
            cache_write += miss
        prev_blocks = list(curr_blocks)

    cost_units = (uncached * 1.0 + cache_read * read_mult + cache_write * write_mult) / 1000.0
    final_ctx = sum(t for _, t in prev_blocks)
    # 估算末轮高信号占比（静态规范 + 精简事实 / 当前上下文总长度）
    if mode == "C_naive_sliding_window":
        last4_noise = sum(max(0, e.raw_tool_tokens - e.compact_tool_tokens) for e in workload[-4:])
        signal_ratio = max(0.0, (final_ctx - last4_noise) / final_ctx)
    else:
        signal_ratio = max(0.0, (final_ctx - raw_noise_in_ctx) / final_ctx)

    return SimReport(
        name=mode,
        total_input_tokens=total_in,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        uncached_tokens=uncached,
        peak_context_tokens=peak_ctx,
        effective_cost_units=cost_units,
        compactions=compactions,
        signal_ratio=signal_ratio,
    )


@dataclass
class WorkingState:
    """CoALA Working Memory：不可丢失字段锚点 + 外存工件索引."""
    goal: str
    constraints: list[str]
    verified_metrics: dict[str, str] = field(default_factory=dict)
    artifact_refs: dict[str, str] = field(default_factory=dict)


class CoALAMemoryStore:
    """最小可审计 CoALA 长期记忆库（Semantic + Episodic，SQLite 内存/文件后端）."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope TEXT NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('semantic', 'episodic', 'procedural')),
                mem_key TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                supersedes INTEGER
            )
            """
        )

    def upsert_semantic(self, scope: str, key: str, content: str, source: str) -> int:
        """语义记忆：同 scope+key 新结论显式取代旧版本，保留审计链."""
        with self.conn:
            old = self.conn.execute(
                "SELECT id, content FROM memories WHERE scope=? AND kind='semantic' AND mem_key=? AND active=1",
                (scope, key),
            ).fetchone()
            if old and old[1] == content:
                return int(old[0])
            old_id = int(old[0]) if old else None
            if old_id is not None:
                self.conn.execute("UPDATE memories SET active=0 WHERE id=?", (old_id,))
            cur = self.conn.execute(
                "INSERT INTO memories(scope, kind, mem_key, content, source, active, supersedes) "
                "VALUES(?, 'semantic', ?, ?, ?, 1, ?)",
                (scope, key, content, source, old_id),
            )
            return int(cur.lastrowid)

    def record_episode(self, scope: str, key: str, episode: dict[str, str], source: str) -> int:
        """情景记忆：追加保存“触发条件 → 动作 → 结果 → 教训”，不覆盖历史案例."""
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO memories(scope, kind, mem_key, content, source, active) "
                "VALUES(?, 'episodic', ?, ?, ?, 1)",
                (scope, key, json.dumps(episode, ensure_ascii=False), source),
            )
            return int(cur.lastrowid)

    def recall(self, scope: str, kind: str | None = None) -> list[tuple[str, str, str]]:
        """按严格作用域检索活跃记忆，防止跨项目偏好泄漏."""
        if kind:
            rows = self.conn.execute(
                "SELECT mem_key, content, source FROM memories WHERE scope=? AND kind=? AND active=1 ORDER BY id",
                (scope, kind),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT mem_key, content, source FROM memories WHERE scope=? AND active=1 ORDER BY id",
                (scope,),
            ).fetchall()
        return [(r[0], r[1], r[2]) for r in rows]


def verify_coala_and_offloading() -> dict[str, object]:
    """验证大返回外存卸载可还原性 + CoALA 记忆版本取代与作用域隔离."""
    with tempfile.TemporaryDirectory() as tmp:
        artifact_dir = Path(tmp)
        raw_log = artifact_dir / "day32_seed_ablation.log"
        raw_payload = "\n".join(
            [f"[step {i:03d}] seed=42 loss={0.08 - i * 0.0002:.5f} mPSNR={29.1 + i * 0.01:.2f}" for i in range(240)]
            + ["SUMMARY: F2 StableSEBlock mPSNR=31.62±0.28 dB, SAM=2.41±0.03 deg"]
        )
        raw_log.write_text(raw_payload, encoding="utf-8")

        # 1. Working Memory 保存不可丢失字段 + 外存指针
        wm = WorkingState(
            goal="复核 Day 32 消融并输出可复现报告",
            constraints=["禁止自动 git push", "必须报告 mean±std 与 shared_vmax"],
            verified_metrics={"F2_mPSNR": "31.62±0.28 dB", "M3_mPSNR": "28.43±2.48 dB"},
            artifact_refs={"day32_raw_log": str(raw_log)},
        )

        # 2. 断言压缩句柄可 100% 回溯原始日志末行精确数字
        recovered_tail = Path(wm.artifact_refs["day32_raw_log"]).read_text(encoding="utf-8").splitlines()[-1]
        assert "31.62±0.28 dB" in recovered_tail
        assert "禁止自动 git push" in wm.constraints

        # 3. CoALA 长期记忆：语义版本取代 + 情景追加 + 作用域隔离
        store = CoALAMemoryStore()
        v1 = store.upsert_semantic("project:hsi-msi", "se_gate", "使用标准 Sigmoid SEBlock", "day32-round1")
        v2 = store.upsert_semantic("project:hsi-msi", "se_gate", "使用零初始化 1+0.5*tanh StableSEBlock", "day32-round2")
        store.upsert_semantic("project:dip-exam", "se_gate", "课程考试不涉及深层 SE 门控", "dip-syllabus")
        store.record_episode(
            "project:hsi-msi",
            "se_collapse_recovery",
            {
                "trigger": "4 层 ResBlock 叠加 Sigmoid SE, lr=2.5e-3",
                "outcome": "mPSNR 跌至 28.43±2.48 dB",
                "fix": "末层全零初始化改为 1+0.5*tanh 恒等直通，恢复至 31.62±0.28 dB",
            },
            "hsi_msi_fusion/experiments/ablation_log.md",
        )

        hsi_sem = store.recall("project:hsi-msi", "semantic")
        dip_sem = store.recall("project:dip-exam", "semantic")
        hsi_epi = store.recall("project:hsi-msi", "episodic")
        assert v2 > v1 and len(hsi_sem) == 1 and "StableSEBlock" in hsi_sem[0][1]
        assert len(dip_sem) == 1 and "课程考试" in dip_sem[0][1]
        assert len(hsi_epi) == 1

        return {
            "raw_log_chars": len(raw_payload),
            "ref_chars": len(json.dumps(wm.artifact_refs, ensure_ascii=False)),
            "semantic_active_hsi": hsi_sem[0][1],
            "semantic_isolated_dip": dip_sem[0][1],
            "episodic_recalled": len(hsi_epi),
            "integrity_passed": True,
        }


def main() -> None:
    workload = build_hsi_research_workload()
    modes = [
        "A_naive_no_cache",
        "B_dynamic_prefix",
        "C_naive_sliding_window",
        "D_context_engineered",
    ]
    reports = [simulate_strategy(m, workload) for m in modes]

    print("=== Day 33: 12-Turn HSI-MSI Agent Context Engineering Benchmark ===")
    header = f"{'Strategy':<24} {'TotalIn':>9} {'PeakCtx':>8} {'HitRate':>8} {'Cost(1k)':>9} {'Compact':>8} {'Signal%':>8}"
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.name:<24} {r.total_input_tokens:>9,d} {r.peak_context_tokens:>8,d} "
            f"{r.hit_rate * 100:>7.1f}% {r.effective_cost_units:>9.2f} "
            f"{r.compactions:>8d} {r.signal_ratio * 100:>7.1f}%"
        )

    base = reports[0].effective_cost_units
    dyn = reports[1].effective_cost_units
    eng = reports[3].effective_cost_units
    print(f"\nDynamic prefix penalty vs no-cache : +{(dyn / base - 1) * 100:.1f}%")
    print(f"Context Engineered savings vs naive: -{(1 - eng / base) * 100:.1f}% ({base / eng:.2f}x cheaper)")
    print(f"Peak context reduction (A -> D)    : {reports[0].peak_context_tokens:,d} -> {reports[3].peak_context_tokens:,d} tokens (-{(1 - reports[3].peak_context_tokens / reports[0].peak_context_tokens) * 100:.1f}%)")

    mem_stats = verify_coala_and_offloading()
    print("\n=== CoALA Memory & Offloading Integrity Verification ===")
    for k, v in mem_stats.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
