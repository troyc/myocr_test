"""Unit tests for JSON extraction and CLI stdout parsers."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from ocrbench.prompts import extract_json_from_text
from ocrbench.runners import get_runner


class TestJsonExtraction(unittest.TestCase):
    def test_raw_json(self) -> None:
        obj, err = extract_json_from_text('{"a": 1, "b": "x"}')
        self.assertIsNone(err)
        self.assertEqual(obj, {"a": 1, "b": "x"})

    def test_fenced_json(self) -> None:
        text = "Here is the result:\n```json\n{\"names\": [\"Ada\"]}\n```"
        obj, err = extract_json_from_text(text)
        self.assertIsNone(err)
        self.assertEqual(obj, {"names": ["Ada"]})

    def test_prose_wrapped_json(self) -> None:
        text = "Based on the scan, {\"ok\": true, \"count\": 2} is extracted."
        obj, err = extract_json_from_text(text)
        self.assertIsNone(err)
        self.assertEqual(obj, {"ok": True, "count": 2})

    def test_empty_returns_error(self) -> None:
        obj, err = extract_json_from_text("   ")
        self.assertIsNone(obj)
        self.assertIsNotNone(err)


class TestRunnerParsers(unittest.TestCase):
    def test_pi_ndjson_success(self) -> None:
        runner = get_runner("pi")
        lines = [
            json.dumps({"type": "session", "version": 3}),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "stop",
                        "content": [
                            {"type": "thinking", "thinking": "..."},
                            {"type": "text", "text": '{"names": ["Norman L. Myers"]}'},
                        ],
                        "usage": {
                            "input": 677,
                            "output": 1134,
                            "reasoning": 1098,
                            "totalTokens": 1811,
                            "cost": {"total": 0.00155},
                        },
                    },
                }
            ),
        ]
        res = runner.parse_stdout(
            doc_id="smoke_01",
            model="openrouter/openai/gpt-5.4-nano",
            effort=None,
            mode="vision-only",
            command=["pi"],
            exit_code=0,
            latency_s=1.2,
            stdout="\n".join(lines),
            stderr="",
        )
        self.assertTrue(res.parse_ok)
        self.assertEqual(res.parsed_json, {"names": ["Norman L. Myers"]})
        self.assertFalse(res.mode_violation)
        assert res.usage is not None
        self.assertEqual(res.usage.thinking_tokens, 1098)
        self.assertAlmostEqual(res.usage.cost_usd or 0.0, 0.00155)

    def test_pi_api_error_marked_failed(self) -> None:
        runner = get_runner("pi")
        lines = [
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "error",
                        "errorMessage": "401 This API key has expired.",
                        "content": [],
                        "usage": {"input": 0, "output": 0, "totalTokens": 0},
                    },
                }
            )
        ]
        res = runner.parse_stdout(
            doc_id="smoke_01",
            model="opencode-go/gemini-4-argon",
            effort=None,
            mode="vision-only",
            command=["pi"],
            exit_code=0,
            latency_s=0.2,
            stdout="\n".join(lines),
            stderr="",
        )
        self.assertFalse(res.parse_ok)
        self.assertEqual(res.exit_code, 1)
        self.assertIn("401", res.parse_error or "")

    def test_omp_ndjson_with_tool_violation(self) -> None:
        runner = get_runner("omp")
        lines = [
            json.dumps({"type": "tool_execution_start", "toolName": "bash"}),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "stop",
                        "content": [{"type": "text", "text": '{"names": ["Dorothy M. Myers"]}'}],
                        "usage": {"input": 100, "output": 20, "reasoningTokens": 10, "totalTokens": 120},
                    },
                }
            ),
        ]
        res = runner.parse_stdout(
            doc_id="smoke_01",
            model="openai-codex/gpt-5.6-luna",
            effort=None,
            mode="vision-only",
            command=["omp"],
            exit_code=0,
            latency_s=1.0,
            stdout="\n".join(lines),
            stderr="",
        )
        self.assertTrue(res.parse_ok)
        self.assertTrue(res.mode_violation)
        self.assertEqual(res.tool_calls, ["bash"])

    def test_claude_stream_json_success(self) -> None:
        runner = get_runner("claude")
        lines = [
            json.dumps(
                {
                    "type": "assistant",
                    "message": {"content": [{"type": "tool_use", "name": "Read"}]},
                }
            ),
            json.dumps(
                {
                    "type": "assistant",
                    "message": {"content": [{"type": "tool_use", "name": "StructuredOutput"}]},
                }
            ),
            json.dumps(
                {
                    "type": "result",
                    "is_error": False,
                    "result": "",
                    "structured_output": {"names": ["Norman L. Myers", "Dorothy M. Myers"]},
                    "total_cost_usd": 0.0042,
                    "usage": {
                        "input_tokens": 4,
                        "output_tokens": 532,
                        "cache_read_input_tokens": 100,
                        "cache_creation_input_tokens": 200,
                        "output_tokens_details": {"thinking_tokens": 351},
                    },
                }
            ),
        ]
        res = runner.parse_stdout(
            doc_id="smoke_01",
            model="haiku",
            effort=None,
            mode="vision-only",
            command=["claude"],
            exit_code=0,
            latency_s=3.5,
            stdout="\n".join(lines),
            stderr="",
        )
        self.assertTrue(res.parse_ok)
        self.assertFalse(res.mode_violation)
        self.assertEqual(res.tool_calls, ["Read", "StructuredOutput"])
        assert res.usage is not None
        self.assertEqual(res.usage.thinking_tokens, 351)

    def test_agy_stream_json_and_violation(self) -> None:
        runner = get_runner("agy")
        lines = [
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {"step_index": 2, "step_type": "tool", "state": "ACTIVE", "tool_name": "read_file"},
                }
            ),
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {"step_index": 2, "step_type": "tool", "state": "DONE", "tool_name": "read_file"},
                }
            ),
            json.dumps(
                {
                    "event": "step_update",
                    "step_update": {"step_index": 3, "step_type": "tool", "state": "DONE", "tool_name": "run_command"},
                }
            ),
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "response": '{"names": ["Norman L. Myers"]}',
                        "structured_output": {"names": ["Norman L. Myers"]},
                        "usage": {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050},
                    },
                }
            ),
        ]
        res = runner.parse_stdout(
            doc_id="smoke_01",
            model="gemini-4-carbon-low",
            effort=None,
            mode="vision-only",
            command=["agy"],
            exit_code=0,
            latency_s=4.0,
            stdout="\n".join(lines),
            stderr="",
        )
        self.assertTrue(res.parse_ok)
        self.assertEqual(res.tool_calls, ["read_file", "run_command"])
        self.assertTrue(res.mode_violation)

    def test_pi_and_omp_omit_model_flag_when_none(self) -> None:
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        pi_cmd = get_runner("pi").build_command(
            local_image=Path("/tmp/doc_01.jpg"),
            task_prompt="Read",
            json_schema=schema,
            model=None,
            effort=None,
            mode="vision-only",
            tmp_dir=Path("/tmp"),
        )
        omp_cmd = get_runner("omp").build_command(
            local_image=Path("/tmp/doc_01.jpg"),
            task_prompt="Read",
            json_schema=schema,
            model=None,
            effort=None,
            mode="vision-only",
            tmp_dir=Path("/tmp"),
        )
        self.assertNotIn("--model", pi_cmd)
        self.assertNotIn("--model", omp_cmd)

    def test_ndjson_resolves_model_when_none(self) -> None:
        runner = get_runner("pi")
        lines = [
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "stop",
                        "provider": "openrouter",
                        "model": "deepseek/deepseek-flash-latest",
                        "content": [{"type": "text", "text": '{"names": ["Ada"]}'}],
                    },
                }
            )
        ]
        res = runner.parse_stdout(
            doc_id="smoke_01",
            model=None,
            effort=None,
            mode="vision-only",
            command=["pi"],
            exit_code=0,
            latency_s=1.0,
            stdout="\n".join(lines),
            stderr="",
        )
        self.assertTrue(res.parse_ok)
        self.assertEqual(res.model, "deepseek/deepseek-flash-latest")

        omp_lines = [
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "stop",
                        "provider": "llama.cpp",
                        "model": "qwen3.8-flash-next-iq3_s",
                        "content": [{"type": "text", "text": '{"names": ["Ada"]}'}],
                    },
                }
            )
        ]
        omp_res = get_runner("omp").parse_stdout(
            doc_id="smoke_01",
            model=None,
            effort=None,
            mode="vision-only",
            command=["omp"],
            exit_code=0,
            latency_s=1.0,
            stdout="\n".join(omp_lines),
            stderr="",
        )
        self.assertTrue(omp_res.parse_ok)
        self.assertEqual(omp_res.model, "llama.cpp/qwen3.8-flash-next-iq3_s")


if __name__ == "__main__":
    unittest.main()
