# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Parse one Qwen decision and score it against a private, task-specific verifier."""

import importlib
import json
import math
import re


def parse_decision(response: str) -> dict:
    """Decode a visible reply and at most one tool call, ignoring a leading reasoning block."""
    text = response.strip()
    if text.startswith("<think>"):
        _, end, text = text.partition("</think>")
        if not end:
            raise ValueError("Unterminated reasoning block")
    if "<think>" in text or "</think>" in text:
        raise ValueError("Unexpected reasoning boundary")
    calls = []
    match = re.search(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL)
    if match:
        function = json.loads(match.group(1))
        if not isinstance(function, dict) or set(function) != {"name", "arguments"}:
            raise ValueError("Expected a function name and arguments")
        if not isinstance(function["name"], str) or not function["name"].strip():
            raise ValueError("Invalid function name")
        if not isinstance(function["arguments"], dict):
            raise ValueError("Expected a JSON object for arguments")
        calls.append({"type": "function", "function": function})
        text = text[: match.start()] + text[match.end() :]
    if "<tool_call" in text or "</tool_call" in text or not (calls or text.strip()):
        raise ValueError("Expected one non-empty assistant decision")
    return {"role": "assistant", "content": text.strip(), "tool_calls": calls}


def compute_score(
    data_source: str, solution_str: str, ground_truth: str, extra_info: dict, *, grader_module: str
) -> dict[str, float]:
    """Call the configured verifier with the record ID and visible assistant output.

    Only malformed generations are scored locally. Lookup and service failures propagate.
    """
    try:
        candidate = parse_decision(solution_str)
    except (ValueError, RecursionError):
        return {"score": 0.0, "format_valid": 0.0, "tool_call": 0.0}
    grader = importlib.import_module(grader_module)
    score = float(grader.verify(ground_truth, candidate))
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Verifier score must be finite and in [0, 1]")
    return {"score": score, "format_valid": 1.0, "tool_call": float(bool(candidate["tool_calls"]))}
