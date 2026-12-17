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
"""Exercise audio placement, tool parsing, and verifier isolation without a model."""

import json
import sys
from types import SimpleNamespace

import pytest

from examples.grpo_trainer.qwen3_omni.prepare_audio_pivots import convert_record
from verl_omni.utils.reward_score.audio_pivot import compute_score, parse_decision

CALL = '<tool_call>\n{"name":"lookup","arguments":{"id":7}}\n</tool_call>'


def test_ordered_history() -> None:
    """Tool receipts and both audio turns survive without exposing a private answer."""
    recordings = ["/first.wav", "/second.wav"]
    users = [
        {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "file://" + path}}]}
        for path in recordings
    ]
    history = [
        {"role": "system", "content": "policy"},
        users[0],
        {"role": "assistant", "content": None, "tool_calls": parse_decision(CALL)["tool_calls"]},
        {"role": "tool", "content": "receipt"},
        users[1],
    ]
    record = {
        "public": {"record_id": "ref", "messages": history, "audio_paths": recordings},
        "private": {"expect": "hidden"},
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
    }
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: "<|im_start|>system\npolicy tools<|im_end|>\n")
    row = convert_record(record, tokenizer, 12)
    assert row["audios"] == recordings
    contents = [message["content"] for message in row["prompt"]]
    assert contents[:2] == ["policy tools", "<audio>"]
    assert parse_decision(contents[2]) == parse_decision(CALL)
    assert contents[3:] == ["receipt", "<audio>"]
    assert "hidden" not in json.dumps(row)
    assert row["reward_model"]["ground_truth"] == "ref"
    record["public"]["audio_paths"] = recordings[::-1]
    with pytest.raises(ValueError, match="order"):
        convert_record(record, tokenizer, 12)
    users[0]["content"].append({"type": "text", "text": "transcript"})
    with pytest.raises(ValueError, match="only recordings"):
        convert_record(record, tokenizer, 12)


@pytest.mark.parametrize(
    "bad", ["", CALL * 2, "<think>partial", "<tool_call>{}</tool_call>", CALL[:-1], CALL.replace('{"id":7}', "[]")]
)
def test_invalid_decisions(bad: str) -> None:
    """Invalid protocol output never reaches the grader."""
    assert compute_score("audio_pivot", bad, "ref", {}, grader_module="missing")["score"] == 0


@pytest.mark.parametrize(("reply", "score"), [("hello", 1), (CALL, 0), ("hello " + CALL, 0.5)])
def test_private_grader(monkeypatch: pytest.MonkeyPatch, reply: str, score: float) -> None:
    """Preserve partial credit and hide any tool calls inside the reasoning segment."""

    def verify(key: str, candidate: dict) -> float:
        assert key == "ref"
        assert candidate["content"] == ("hello" if "hello" in reply else "")
        assert len(candidate["tool_calls"]) == int(CALL in reply)
        return score

    monkeypatch.setitem(sys.modules, "grader", SimpleNamespace(verify=verify))
    result = compute_score("audio_pivot", f"<think>{CALL}</think>{reply}", "ref", {}, grader_module="grader")
    assert result["score"] == score
    assert result["format_valid"] == 1


def test_grader_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A service failure must not create a training label."""

    def unavailable(key: str, candidate: dict) -> float:
        raise TimeoutError

    monkeypatch.setitem(sys.modules, "grader", SimpleNamespace(verify=unavailable))
    with pytest.raises(TimeoutError):
        compute_score("audio_pivot", "hello", "ref", {}, grader_module="grader")
