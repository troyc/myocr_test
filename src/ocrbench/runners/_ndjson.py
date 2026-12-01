"""Shared NDJSON parser for pi and omp runners (pi-coding-agent wire format)."""

from __future__ import annotations

import json
from typing import Any

from ocrbench.models import EvalMode, RunnerName, RunResult, UsageStats
from ocrbench.prompts import extract_json_from_text
from ocrbench.runners.base import check_mode_violation


def parse_pi_omp_ndjson(
    *,
    runner: RunnerName,
    doc_id: str,
    model: str | None,
    effort: str | None,
    mode: EvalMode,
    command: list[str],
    exit_code: int,
    latency_s: float,
    stdout: str,
    stderr: str,
    allowed_vision_tools: set[str],
) -> RunResult:
    """Parse NDJSON event stream emitted by `pi --mode json` and `omp --mode json`."""
    assistant_messages: list[dict[str, Any]] = []
    tool_calls: list[str] = []
    api_error: str | None = None

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        etype = event.get("type")
        if etype == "tool_execution_start":
            tool_name = event.get("toolName") or event.get("name")
            if isinstance(tool_name, str) and tool_name:
                tool_calls.append(tool_name)
        elif etype in ("message_end", "turn_end"):
            msg = event.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                assistant_messages.append(msg)
        elif etype == "agent_end":
            for msg in event.get("messages") or []:
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    assistant_messages.append(msg)

    # Deduplicate tool calls while preserving order if seen in both events and content
    seen_tools_from_content: list[str] = []
    text_chunks: list[str] = []
    final_msg: dict[str, Any] | None = assistant_messages[-1] if assistant_messages else None

    # Use message_end/turn_end messages (agent_end duplicates them, so inspect unique or last)
    for msg in assistant_messages:
        if msg.get("stopReason") == "error" and msg.get("errorMessage"):
            api_error = str(msg["errorMessage"])
        for block in msg.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype in ("toolCall", "tool_use"):
                name = block.get("name")
                if isinstance(name, str) and name:
                    seen_tools_from_content.append(name)

    if final_msg is not None:
        for block in final_msg.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                t = block.get("text")
                if isinstance(t, str):
                    text_chunks.append(t)

    if not tool_calls and seen_tools_from_content:
        tool_calls = seen_tools_from_content

    assistant_text = "\n".join(text_chunks).strip()
    usage = _extract_usage(final_msg)
    resolved_model = _resolve_model(model, final_msg)

    if api_error:
        effective_exit = exit_code if exit_code != 0 else 1
        return RunResult(
            doc_id=doc_id,
            runner=runner,
            model=resolved_model,
            effort=effort,
            mode=mode,
            exit_code=effective_exit,
            latency_s=latency_s,
            assistant_text=assistant_text,
            parsed_json=None,
            parse_ok=False,
            parse_error=f"API error: {api_error}",
            tool_calls=tool_calls,
            mode_violation=check_mode_violation(mode, tool_calls, allowed_vision_tools),
            usage=usage,
            command=command,
            raw_stdout=stdout,
            raw_stderr=stderr,
        )

    parsed_json, parse_error = extract_json_from_text(assistant_text)
    if exit_code != 0 and parsed_json is None:
        parse_error = parse_error or f"Process exited with code {exit_code}"

    return RunResult(
        doc_id=doc_id,
        runner=runner,
        model=resolved_model,
        effort=effort,
        mode=mode,
        exit_code=exit_code,
        latency_s=latency_s,
        assistant_text=assistant_text,
        parsed_json=parsed_json,
        parse_ok=parsed_json is not None,
        parse_error=parse_error,
        tool_calls=tool_calls,
        mode_violation=check_mode_violation(mode, tool_calls, allowed_vision_tools),
        usage=usage,
        command=command,
        raw_stdout=stdout,
        raw_stderr=stderr,
    )


def _resolve_model(model: str | None, final_msg: dict[str, Any] | None) -> str:
    if model:
        return model
    if final_msg:
        msg_model = final_msg.get("model")
        provider = final_msg.get("provider")
        if isinstance(msg_model, str) and msg_model:
            if isinstance(provider, str) and provider and "/" not in msg_model:
                return f"{provider}/{msg_model}"
            return msg_model
    return "default"


def _extract_usage(msg: dict[str, Any] | None) -> UsageStats | None:
    if not msg:
        return None
    u = msg.get("usage")
    if not isinstance(u, dict):
        return None
    cost = u.get("cost") if isinstance(u.get("cost"), dict) else {}
    thinking = u.get("reasoningTokens")
    if thinking is None:
        thinking = u.get("reasoning")
    return UsageStats(
        input_tokens=u.get("input"),
        output_tokens=u.get("output"),
        cache_read_tokens=u.get("cacheRead"),
        cache_write_tokens=u.get("cacheWrite"),
        thinking_tokens=thinking,
        total_tokens=u.get("totalTokens"),
        cost_usd=cost.get("total"),
    )
