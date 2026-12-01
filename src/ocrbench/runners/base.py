"""Base runner interface and isolated per-item temp sandbox."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ocrbench.models import EvalMode, RunnerName, RunResult


def check_mode_violation(
    mode: EvalMode,
    tool_calls: list[str],
    allowed_read_tools: set[str],
) -> bool:
    """Return True if a vision-only run invoked any disallowed tool."""
    if mode != "vision-only":
        return False
    return any(tool not in allowed_read_tools for tool in tool_calls)


class BaseRunner(ABC):
    """Abstract base class for agent CLI benchmark runners."""

    name: RunnerName
    uses_file_attachment: bool = False
    allowed_vision_tools: set[str] = set()

    def run_item(
        self,
        doc_id: str,
        image_path: Path,
        task_prompt: str,
        json_schema: dict[str, Any],
        model: str | None = None,
        effort: str | None = None,
        mode: EvalMode = "vision-only",
        timeout_s: int = 120,
    ) -> RunResult:
        """Execute a single image task inside an isolated temp directory."""
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        with tempfile.TemporaryDirectory(prefix="ocrbench_") as tmp:
            tmp_dir = Path(tmp)
            local_name = f"{doc_id}{image_path.suffix.lower()}"
            local_image = tmp_dir / local_name
            shutil.copy2(image_path, local_image)

            cmd = self.build_command(
                local_image=local_image,
                task_prompt=task_prompt,
                json_schema=json_schema,
                model=model,
                effort=effort,
                mode=mode,
                tmp_dir=tmp_dir,
            )

            started = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=tmp_dir,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                latency_s = round(time.monotonic() - started, 3)
                return self.parse_stdout(
                    doc_id=doc_id,
                    model=model,
                    effort=effort,
                    mode=mode,
                    command=cmd,
                    exit_code=proc.returncode,
                    latency_s=latency_s,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                )
            except subprocess.TimeoutExpired as exc:
                latency_s = round(time.monotonic() - started, 3)
                stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
                stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
                return RunResult(
                    doc_id=doc_id,
                    runner=self.name,
                    model=model or "default",
                    effort=effort,
                    mode=mode,
                    exit_code=-1,
                    latency_s=latency_s,
                    parse_ok=False,
                    parse_error=f"Timed out after {timeout_s}s",
                    command=cmd,
                    raw_stdout=stdout,
                    raw_stderr=stderr,
                )

    @abstractmethod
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
        """Build the CLI command list to execute inside tmp_dir."""

    @abstractmethod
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
        """Parse CLI stdout/stderr into a normalized RunResult."""
