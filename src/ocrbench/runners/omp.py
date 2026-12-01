"""Runner adapter for the `omp` CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ocrbench.models import EvalMode, RunnerName, RunResult
from ocrbench.prompts import build_prompt
from ocrbench.runners._ndjson import parse_pi_omp_ndjson
from ocrbench.runners.base import BaseRunner


class OmpRunner(BaseRunner):
    """Execute benchmark items via `omp -p --mode json`."""

    name: RunnerName = "omp"
    uses_file_attachment: bool = True
    allowed_vision_tools: set[str] = set()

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
            uses_file_attachment=True,
        )
        cmd = [
            "omp",
            "-p",
            "--no-session",
            "--no-extensions",
            "--no-skills",
            "--no-lsp",
            "--mode",
            "json",
            "--cwd",
            str(tmp_dir),
        ]
        if model:
            cmd.extend(["--model", model])
        if effort:
            cmd.extend(["--thinking", effort])
        if mode == "vision-only":
            cmd.append("--no-tools")
        else:
            cmd.extend(["--tools", "read,bash", "--auto-approve"])
        cmd.extend([f"@{local_image.name}", prompt])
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
        return parse_pi_omp_ndjson(
            runner=self.name,
            doc_id=doc_id,
            model=model,
            effort=effort,
            mode=mode,
            command=command,
            exit_code=exit_code,
            latency_s=latency_s,
            stdout=stdout,
            stderr=stderr,
            allowed_vision_tools=self.allowed_vision_tools,
        )
