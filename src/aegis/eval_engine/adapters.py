"""Standard Agent Benchmark Trajectory Adapters (tau-bench & BFCL Multi-Turn).

Converts raw rollout logs from established public agent evaluation suites into
strict Aegis `TrajectoryDAG` objects grouped by task/scenario for statistical
TDI, SPRT, ECRT, and baseline comparison.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from aegis.core.models import ModelTier, Span, SpanType, ToolNode, TrajectoryDAG
from aegis.core.pricing import PricingRegistry


def _safe_parse_json_args(raw_args: Any) -> Dict[str, Any]:
    """Parse tool-call arguments from dict or JSON string without raising."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except Exception:
            return {"raw_arguments": raw_args}
    return {}


def _safe_ast_literal(node: ast.AST) -> Any:
    """Safely convert a Python AST argument expression into a Python value."""
    try:
        return ast.literal_eval(node)
    except Exception:
        try:
            return ast.unparse(node)
        except Exception:
            return "<expr>"


def parse_pythonic_tool_call(call_str: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Safely parse a BFCL-style Pythonic function call string using `ast.parse`.

    Examples:
        "cd(folder='docs')" -> ("cd", {"folder": "docs"})
        "GorillaFileSystem.mv(source='a.txt', destination='b.txt')"
            -> ("GorillaFileSystem.mv", {"source": "a.txt", "destination": "b.txt"})
    """
    text = call_str.strip()
    if not text:
        return None
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return None

    expr = tree.body
    if not isinstance(expr, ast.Call):
        return None

    # Resolve function or dotted method name
    func_node = expr.func
    if isinstance(func_node, ast.Name):
        tool_name = func_node.id
    elif isinstance(func_node, ast.Attribute):
        try:
            tool_name = ast.unparse(func_node)
        except Exception:
            tool_name = func_node.attr
    else:
        return None

    args_dict: Dict[str, Any] = {}
    for idx, pos_arg in enumerate(expr.args):
        args_dict[f"arg_{idx}"] = _safe_ast_literal(pos_arg)
    for kw in expr.keywords:
        key = kw.arg if kw.arg is not None else "**kwargs"
        args_dict[key] = _safe_ast_literal(kw.value)

    return tool_name, args_dict


def _load_json_or_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load records from either a JSON array/object file or a JSONL file."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("[") or raw.startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [r for r in parsed if isinstance(r, dict)]
            if isinstance(parsed, dict):
                return [parsed]
        except json.JSONDecodeError:
            pass
    records: List[Dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if isinstance(item, dict):
            records.append(item)
    return records


class TauBenchAdapter:
    """Adapter converting tau-bench (Retail / Airline) rollout logs into Aegis TrajectoryDAGs.

    Supports both:
    1. Full OpenAI-format conversation trajectories (`record["traj"]` with assistant `tool_calls`
       and `tool` response messages).
    2. Compact action-sequence records (`record["actions"]` with `{"name": ..., "kwargs": ...}`),
       commonly used for tau-bench golden ground-truth reference trajectories.
    """

    def __init__(
        self,
        domain: str = "retail",
        default_model: str = "gpt-4o",
        pricing_registry: Optional[PricingRegistry] = None,
    ) -> None:
        self.domain = domain
        self.default_model = default_model
        self.pricing_registry = pricing_registry or PricingRegistry()

    def from_record(self, record: Dict[str, Any]) -> TrajectoryDAG:
        """Convert a single tau-bench rollout dictionary into a TrajectoryDAG."""
        task_id = str(record.get("task_id", record.get("id", "unknown")))
        trial = record.get("trial", record.get("rollout_idx", 0))
        scenario_id = f"tau_bench_{self.domain}_task_{task_id}"
        trajectory_id = f"{scenario_id}_trial_{trial}"

        reward = float(record.get("reward", 0.0) or 0.0)
        resolved = bool(record.get("resolved")) if "resolved" in record else (reward >= 1.0 - 1e-9)

        model_name = str(
            record.get("model")
            or record.get("model_name")
            or (record.get("info") or {}).get("model")
            or self.default_model
        )

        dag = TrajectoryDAG(
            trajectory_id=trajectory_id,
            scenario_id=scenario_id,
            resolved=resolved,
            metadata={
                "benchmark": "tau-bench",
                "domain": self.domain,
                "task_id": task_id,
                "trial": trial,
                "reward": reward,
                "model_name": model_name,
            },
        )

        # Case 1: OpenAI-style multi-turn message trace (`traj` or `messages`)
        messages = record.get("traj") or record.get("messages")
        if isinstance(messages, list) and messages:
            self._populate_from_messages(dag, messages)
        # Case 2: Ground-truth or compact action list (`actions`)
        elif isinstance(record.get("actions"), list):
            self._populate_from_actions(dag, record["actions"])

        # Attach token/cost telemetry if present in record or record["info"]
        usage = record.get("usage") or (record.get("info") or {}).get("usage") or {}
        if isinstance(usage, dict) and (
            "prompt_tokens" in usage or "input_tokens" in usage or "completion_tokens" in usage
        ):
            p_tok = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
            c_tok = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
            cached = int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                or usage.get("cache_read_input_tokens", 0)
                or 0
            )
            duration_ms = float(record.get("duration_ms", 0.0) or 0.0)
            pricing = self.pricing_registry.get(model_name)
            tier = pricing.tier if pricing else ModelTier.FRONTIER_CLOUD
            cost_usd = (
                pricing.compute_cost(
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    duration_ms=duration_ms,
                    cached_prompt_tokens=cached,
                )
                if pricing
                else float(record.get("cost_usd", 0.0) or 0.0)
            )
            dag.add_span(
                Span(
                    name=f"tau_bench_rollout:{model_name}",
                    span_type=SpanType.LLM_INFERENCE,
                    model_tier=tier,
                    model_name=model_name,
                    start_time_ms=0.0,
                    end_time_ms=duration_ms,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    cost_usd=cost_usd,
                    attributes={"cached_tokens": cached} if cached > 0 else {},
                )
            )

        return dag

    def _populate_from_messages(self, dag: TrajectoryDAG, messages: List[Dict[str, Any]]) -> None:
        """Extract ToolNodes and turn-level causal edges from OpenAI-style chat traces."""
        # Index tool responses by tool_call_id so we can attach outputs/errors to each ToolNode
        tool_outputs: Dict[str, Tuple[Any, str]] = {}
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "tool" and msg.get("tool_call_id"):
                content = msg.get("content", "")
                is_err = isinstance(content, str) and content.strip().lower().startswith("error")
                tool_outputs[str(msg["tool_call_id"])] = (content, "error" if is_err else "success")

        prev_turn_node_ids: List[str] = []
        step_counter = 0

        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            tool_calls = msg.get("tool_calls") or []
            if not isinstance(tool_calls, list) or not tool_calls:
                continue

            current_turn_node_ids: List[str] = []
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                tool_name = str(fn.get("name", "")).strip()
                if not tool_name:
                    continue
                raw_args = fn.get("arguments", fn.get("kwargs", {}))
                args_dict = _safe_parse_json_args(raw_args)
                tc_id = str(tc.get("id", ""))
                output, status = tool_outputs.get(tc_id, (None, "success"))

                step_counter += 1
                node_id = f"step_{step_counter}"
                node = ToolNode(
                    node_id=node_id,
                    tool_name=tool_name,
                    arguments=args_dict,
                    output=output,
                    status=status,
                )
                dag.add_tool_node(node)
                for parent_id in prev_turn_node_ids:
                    dag.add_dependency(parent_id, node_id)
                current_turn_node_ids.append(node_id)

            if current_turn_node_ids:
                prev_turn_node_ids = current_turn_node_ids

    def _populate_from_actions(self, dag: TrajectoryDAG, actions: List[Dict[str, Any]]) -> None:
        """Extract sequential ToolNodes from compact tau-bench action lists."""
        prev_id: Optional[str] = None
        for idx, act in enumerate(actions):
            if not isinstance(act, dict):
                continue
            tool_name = str(act.get("name") or act.get("tool_name") or "").strip()
            if not tool_name:
                continue
            raw_args = act.get("kwargs", act.get("arguments", {}))
            node_id = f"step_{idx + 1}"
            node = ToolNode(
                node_id=node_id,
                tool_name=tool_name,
                arguments=_safe_parse_json_args(raw_args),
                status="success",
            )
            dag.add_tool_node(node)
            if prev_id is not None:
                dag.add_dependency(prev_id, node_id)
            prev_id = node_id

    def from_records(self, records: Sequence[Dict[str, Any]]) -> Dict[str, List[TrajectoryDAG]]:
        """Convert multiple tau-bench rollout records and group them by scenario_id."""
        grouped: Dict[str, List[TrajectoryDAG]] = {}
        for rec in records:
            dag = self.from_record(rec)
            grouped.setdefault(dag.scenario_id, []).append(dag)
        return grouped

    def from_file(self, path: Union[str, Path]) -> Dict[str, List[TrajectoryDAG]]:
        """Load tau-bench JSON or JSONL rollout logs and group TrajectoryDAGs by scenario_id."""
        return self.from_records(_load_json_or_jsonl(path))


class BFCLAdapter:
    """Adapter converting Berkeley Function Calling Leaderboard (BFCL v3) multi-turn traces into TrajectoryDAGs.

    Supports:
    - Multi-turn Pythonic call strings: `[["cd(folder='docs')", "ls(a=True)"], ["cat(file_name='a.txt')"]]`
    - Single-turn list of Pythonic calls or structured tool-call dicts: `[{"name": ..., "arguments": ...}]`
    - Preserves intra-turn parallelism as DAG fan-out/fan-in edges across consecutive turns.
    """

    def __init__(
        self,
        category: str = "multi_turn_base",
        default_model: str = "unknown_model",
        pricing_registry: Optional[PricingRegistry] = None,
    ) -> None:
        self.category = category
        self.default_model = default_model
        self.pricing_registry = pricing_registry or PricingRegistry()

    def from_record(self, record: Dict[str, Any]) -> TrajectoryDAG:
        """Convert a single BFCL result record into a TrajectoryDAG."""
        sample_id = str(record.get("id", record.get("task_id", "unknown")))
        trial = record.get("trial", record.get("rollout_idx", 0))
        scenario_id = f"bfcl_{self.category}_{sample_id}"
        trajectory_id = f"{scenario_id}_trial_{trial}"

        if "resolved" in record:
            resolved = bool(record["resolved"])
        elif "valid" in record:
            resolved = bool(record["valid"])
        else:
            resolved = bool(record.get("score", 0.0) >= 1.0)

        model_name = str(record.get("model_name") or record.get("model") or self.default_model)
        dag = TrajectoryDAG(
            trajectory_id=trajectory_id,
            scenario_id=scenario_id,
            resolved=resolved,
            metadata={
                "benchmark": "bfcl",
                "category": self.category,
                "sample_id": sample_id,
                "trial": trial,
                "model_name": model_name,
            },
        )

        raw_turns = record.get("result") or record.get("turns") or record.get("tool_calls") or []
        turns = self._normalize_turns(raw_turns)

        prev_turn_node_ids: List[str] = []
        step_counter = 0

        for turn_calls in turns:
            current_turn_node_ids: List[str] = []
            for call_item in turn_calls:
                parsed = self._parse_call_item(call_item)
                if parsed is None:
                    continue
                tool_name, args_dict = parsed
                step_counter += 1
                node_id = f"step_{step_counter}"
                node = ToolNode(
                    node_id=node_id,
                    tool_name=tool_name,
                    arguments=args_dict,
                    status="success",
                )
                dag.add_tool_node(node)
                for parent_id in prev_turn_node_ids:
                    dag.add_dependency(parent_id, node_id)
                current_turn_node_ids.append(node_id)

            if current_turn_node_ids:
                prev_turn_node_ids = current_turn_node_ids

        # Optional token accounting
        in_tok = int(record.get("input_token_count", record.get("prompt_tokens", 0)) or 0)
        out_tok = int(record.get("output_token_count", record.get("completion_tokens", 0)) or 0)
        latency_ms = float(record.get("latency", 0.0) or 0.0) * 1000.0 if "latency" in record else float(
            record.get("duration_ms", 0.0) or 0.0
        )
        if in_tok > 0 or out_tok > 0:
            pricing = self.pricing_registry.get(model_name)
            tier = pricing.tier if pricing else ModelTier.FRONTIER_CLOUD
            cost_usd = (
                pricing.compute_cost(in_tok, out_tok, latency_ms)
                if pricing
                else float(record.get("cost_usd", 0.0) or 0.0)
            )
            dag.add_span(
                Span(
                    name=f"bfcl_rollout:{model_name}",
                    span_type=SpanType.LLM_INFERENCE,
                    model_tier=tier,
                    model_name=model_name,
                    start_time_ms=0.0,
                    end_time_ms=latency_ms,
                    prompt_tokens=in_tok,
                    completion_tokens=out_tok,
                    cost_usd=cost_usd,
                )
            )

        return dag

    @staticmethod
    def _normalize_turns(raw_turns: Any) -> List[List[Any]]:
        """Normalize flat or nested BFCL turn encodings into a list of turns."""
        if not isinstance(raw_turns, list) or not raw_turns:
            return []
        if any(isinstance(item, list) for item in raw_turns):
            normalized: List[List[Any]] = []
            for item in raw_turns:
                if isinstance(item, list):
                    # Handle 3-level BFCL multi-turn format (turn -> step -> calls)
                    if item and all(isinstance(sub, list) for sub in item):
                        for sub in item:
                            normalized.append(sub)
                    else:
                        normalized.append(item)
                else:
                    normalized.append([item])
            return normalized
        # Flat list: treat each call as its own sequential turn
        return [[item] for item in raw_turns]

    @staticmethod
    def _parse_call_item(item: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Parse either a Pythonic call string or a BFCL dict `{tool_name: {args}}` / `{'name': ..., 'arguments': ...}`."""
        if isinstance(item, str):
            return parse_pythonic_tool_call(item)
        if isinstance(item, dict):
            if "name" in item:
                name = str(item["name"]).strip()
                args = _safe_parse_json_args(item.get("arguments", item.get("kwargs", {})))
                return (name, args) if name else None
            if "function" in item and isinstance(item["function"], dict):
                fn = item["function"]
                name = str(fn.get("name", "")).strip()
                args = _safe_parse_json_args(fn.get("arguments", {}))
                return (name, args) if name else None
            # BFCL compact mapping format: {"cd": {"folder": "docs"}}
            if len(item) == 1:
                only_key, only_val = next(iter(item.items()))
                return str(only_key), _safe_parse_json_args(only_val)
        return None

    def from_records(self, records: Sequence[Dict[str, Any]]) -> Dict[str, List[TrajectoryDAG]]:
        """Convert multiple BFCL records and group them by scenario_id."""
        grouped: Dict[str, List[TrajectoryDAG]] = {}
        for rec in records:
            dag = self.from_record(rec)
            grouped.setdefault(dag.scenario_id, []).append(dag)
        return grouped

    def from_file(self, path: Union[str, Path]) -> Dict[str, List[TrajectoryDAG]]:
        """Load BFCL JSON or JSONL logs and group TrajectoryDAGs by scenario_id."""
        return self.from_records(_load_json_or_jsonl(path))
