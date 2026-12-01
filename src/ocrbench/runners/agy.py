"""Runner adapter for the `agy` (Antigravity) CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ocrbench.models import EvalMode, RunnerName, RunResult, UsageStats
from ocrbench.prompts import build_prompt, extract_json_from_text
from ocrbench.runners.base import BaseRunner, check_mode_violation


class AgyRunner(BaseRunner):
    """Execute benchmark items via `agy --output-format stream-json -p`."""

    name: RunnerName = "agy"
    uses_file_attachment: bool = False
    allowed_vision_tools: set[str] = {"read_file", "view_file", "finish"}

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
        cmd = [
            "agy",
            "--output-format",
            "stream-json",
            "--json-schema",
            json.dumps(json_schema),
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
        ]
        if model:
            cmd.extend(["--model", model])
        if effort:
            cmd.extend(["--effort", effort])
        cmd.extend(["-p", prompt])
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
        tool_calls_by_step: dict[int, str] = {}
        result_obj: dict[str, Any] | None = None
        init_model: str | None = None
        text_deltas: list[str] = []

        for raw_line in stdout.splitlines():
            line = raw_line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = event.get("event")
            if etype == "init":
                init_obj = event.get("init") or {}
                if isinstance(init_obj.get("model"), str):
                    init_model = init_obj["model"]
            elif etype == "step_update":
                su = event.get("step_update") or {}
                if su.get("step_type") == "tool" and su.get("tool_name"):
                    idx = su.get("step_index")
                    key = int(idx) if isinstance(idx, int) else len(tool_calls_by_step)
                    tool_calls_by_step[key] = str(su["tool_name"])
                elif su.get("step_type") == "agent_response" and isinstance(su.get("text_delta"), str):
                    text_deltas.append(su["text_delta"])
            elif etype == "result":
                res = event.get("result")
                if isinstance(res, dict):
                    result_obj = res

        # Fallback: single JSON object if ever invoked with --output-format json
        if result_obj is None and stdout.strip().startswith("{"):
            try:
                maybe = json.loads(stdout.strip())
                if isinstance(maybe, dict) and ("status" in maybe or "response" in maybe):
                    result_obj = maybe
            except json.JSONDecodeError:
                pass

        tool_calls = [tool_calls_by_step[k] for k in sorted(tool_calls_by_step)]

        structured = result_obj.get("structured_output") if result_obj else None
        response_text = (
            str(result_obj.get("response") or "") if result_obj else "".join(text_deltas)
        ).strip()
        if not response_text and isinstance(structured, dict):
            response_text = json.dumps(structured)

        parsed_json: dict[str, Any] | None = None
        parse_error: str | None = None
        if isinstance(structured, dict):
            parsed_json = structured
        else:
            parsed_json, parse_error = extract_json_from_text(response_text)

        status = str(result_obj.get("status") or "").upper() if result_obj else ""
        is_error = bool(status and status != "SUCCESS")
        if is_error and parsed_json is None:
            parse_error = parse_error or f"agy status={status}: {stderr or response_text}"

        usage = _extract_usage(result_obj)
        resolved_model = model or init_model or "default"

        return RunResult(
            doc_id=doc_id,
            runner=self.name,
            model=resolved_model,
            effort=effort,
            mode=mode,
            exit_code=exit_code,
            latency_s=latency_s,
            assistant_text=response_text,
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


def _extract_usage(result_obj: dict[str, Any] | None) -> UsageStats | None:
    if not result_obj:
        return None
    u = result_obj.get("usage")
    if not isinstance(u, dict):
        return None
    return UsageStats(
        input_tokens=u.get("input_tokens"),
        output_tokens=u.get("output_tokens"),
        cache_read_tokens=u.get("cache_read_tokens"),
        thinking_tokens=u.get("thinking_tokens"),
        total_tokens=u.get("total_tokens"),
    )
