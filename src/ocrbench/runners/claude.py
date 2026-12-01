"""Runner adapter for the `claude` (Claude Code) CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ocrbench.models import EvalMode, RunnerName, RunResult, UsageStats
from ocrbench.prompts import build_prompt, extract_json_from_text
from ocrbench.runners.base import BaseRunner, check_mode_violation


class ClaudeRunner(BaseRunner):
    """Execute benchmark items via `claude -p --verbose --output-format stream-json`."""

    name: RunnerName = "claude"
    uses_file_attachment: bool = False
    allowed_vision_tools: set[str] = {"Read", "StructuredOutput"}

    def build_command(
        self,
        local_image: Path,
        task_prompt: str,
        json_schema: dict[str, Any],
        model: str | None,
        effort: str | None,
        mode: EvalMode,
        tmp_dir: Path,
    ) -> list[str]:
        prompt = build_prompt(
            task_prompt=task_prompt,
            json_schema=json_schema,
            image_filename=local_image.name,
            mode=mode,
            uses_file_attachment=False,
        )
        tools = "Read" if mode == "vision-only" else "Read,Bash"
        cmd = [
            "claude",
            "-p",
            "--no-session-persistence",
            "--verbose",
            "--output-format",
            "stream-json",
            "--tools",
            tools,
            "--allowedTools",
            tools,
            "--json-schema",
            json.dumps(json_schema),
            "--dangerously-skip-permissions",
        ]
        if model:
            cmd.extend(["--model", model])
        if effort:
            cmd.extend(["--effort", effort])
        cmd.append(prompt)
        return cmd

    def parse_stdout(
        self,
        *,
        doc_id: str,
        model: str | None,
        effort: str | None,
        mode: EvalMode,
        command: list[str],
        exit_code: int,
        latency_s: float,
        stdout: str,
        stderr: str,
    ) -> RunResult:
        tool_calls: list[str] = []
        result_event: dict[str, Any] | None = None
        init_model: str | None = None
        text_blocks: list[str] = []

        for raw_line in stdout.splitlines():
            line = raw_line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = event.get("type")
            if etype == "system" and event.get("subtype") == "init":
                if isinstance(event.get("model"), str):
                    init_model = event["model"]
            elif etype == "assistant":
                msg = event.get("message") or {}
                for block in msg.get("content") or []:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "tool_use":
                        tname = block.get("name")
                        if isinstance(tname, str) and tname:
                            tool_calls.append(tname)
                    elif block.get("type") == "text":
                        txt = block.get("text")
                        if isinstance(txt, str) and txt.strip():
                            text_blocks.append(txt)
            elif etype == "result":
                result_event = event

        # Fallback: single JSON envelope if ever invoked with --output-format json
        if result_event is None and stdout.strip().startswith("{"):
            try:
                maybe = json.loads(stdout.strip())
                if isinstance(maybe, dict) and "type" in maybe:
                    result_event = maybe
            except json.JSONDecodeError:
                pass

        structured = result_event.get("structured_output") if result_event else None
        result_text = (
            str(result_event.get("result") or "") if result_event else "\n".join(text_blocks)
        ).strip()
        if not result_text and isinstance(structured, dict):
            result_text = json.dumps(structured)

        parsed_json: dict[str, Any] | None = None
        parse_error: str | None = None
        if isinstance(structured, dict):
            parsed_json = structured
        else:
            parsed_json, parse_error = extract_json_from_text(result_text)

        is_error = bool(result_event.get("is_error")) if result_event else False
        if is_error and parsed_json is None:
            parse_error = parse_error or f"Claude reported error: {result_text or stderr}"

        resolved_model = model
        if not resolved_model and result_event and isinstance(result_event.get("modelUsage"), dict):
            keys = list(result_event["modelUsage"].keys())
            if keys:
                resolved_model = str(keys[0])
        resolved_model = resolved_model or init_model or "default"

        usage = _extract_usage(result_event)

        return RunResult(
            doc_id=doc_id,
            runner=self.name,
            model=resolved_model,
            effort=effort,
            mode=mode,
            exit_code=exit_code,
            latency_s=latency_s,
            assistant_text=result_text,
            parsed_json=parsed_json,
            parse_ok=parsed_json is not None and not is_error,
            parse_error=parse_error,
            tool_calls=tool_calls,
            mode_violation=check_mode_violation(mode, tool_calls, self.allowed_vision_tools),
            usage=usage,
            command=command,
            raw_stdout=stdout,
            raw_stderr=stderr,
        )


def _extract_usage(event: dict[str, Any] | None) -> UsageStats | None:
    if not event:
        return None
    u = event.get("usage")
    if not isinstance(u, dict):
        return None
    details = u.get("output_tokens_details") or {}
    inp = u.get("input_tokens")
    out = u.get("output_tokens")
    cr = u.get("cache_read_input_tokens")
    cw = u.get("cache_creation_input_tokens")
    thinking = details.get("thinking_tokens") if isinstance(details, dict) else None
    total = None
    if any(isinstance(v, int) for v in (inp, out, cr, cw)):
        total = sum(v for v in (inp, out, cr, cw) if isinstance(v, int))
    return UsageStats(
        input_tokens=inp,
        output_tokens=out,
        cache_read_tokens=cr,
        cache_write_tokens=cw,
        thinking_tokens=thinking,
        total_tokens=total,
        cost_usd=event.get("total_cost_usd"),
    )
