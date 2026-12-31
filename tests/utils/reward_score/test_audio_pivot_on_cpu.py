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
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.audio_pivot_rl_trainer.data_process.extract_pivots import extract
from examples.audio_pivot_rl_trainer.data_process.select_pivots import select
from examples.audio_pivot_rl_trainer.qwen3_omni.prepare_audio_pivots import convert_record, export_file
from verl_omni.utils.reward_score.audio_pivot import compute_score, parse_decision, verify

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
    "bad",
    [
        "",
        CALL * 2,
        "<think>partial",
        "<think>a<think>b</think>done",
        "<tool_call>{}</tool_call>",
        CALL[:-1],
        CALL.replace('{"id":7}', "[]"),
        CALL.replace('"name":', '"name":"other","name":'),
        CALL.replace('"id":7', '"id":6,"id":7'),
        CALL.replace("7", "NaN"),
        CALL.replace("7", "Infinity"),
        CALL.replace("7", "1e999"),
    ],
)
def test_invalid_decisions(bad: str) -> None:
    """Invalid protocol output never reaches the grader."""
    result = compute_score("audio_pivot", bad, "ref", {}, grader_module="missing")
    assert result == {"score": 0.0, "format_valid": 0.0, "tool_call": 0.0}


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


def test_trace_to_reward(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed tool stays in context but only the recovery and final reply become targets."""
    import pyarrow.parquet as pq

    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    (tmp_path / "turn.wav").touch()
    call = parse_decision(CALL)["tool_calls"][0]
    trace = {
        "task_id": "a",
        "trace_id": "one",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "private transcript", "audio": "turn.wav"},
            {"role": "assistant", "tool_calls": [{**call, "id": "a"}]},
            {"role": "tool", "tool_call_id": "a", "content": "failed", "error": True},
            {"role": "assistant", "tool_calls": [{**call, "id": "b"}], "content": "checking"},
            {"role": "tool", "tool_call_id": "b", "content": "confirmed", "error": False},
            {"role": "assistant", "content": "done"},
        ],
    }
    records = list(extract(trace, tmp_path))
    assert [r["private"]["kind"] for r in records] == ["mixed", "pure_text"]
    path = tmp_path / "data.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: "<|im_start|>system\npolicy tools<|im_end|>\n")
    db_path = tmp_path / "refs.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE refs(id TEXT PRIMARY KEY,payload TEXT NOT NULL)")
        export_file(path, tmp_path / "train.parquet", tokenizer, db)
    rows = pq.read_table(tmp_path / "train.parquet").to_pylist()
    assert "private transcript" not in json.dumps(rows)
    assert rows[0]["prompt"][-1] == {"role": "tool", "content": "failed"}
    assert rows[1]["prompt"][-1]["content"] == "confirmed"
    monkeypatch.setenv("PIVOT_DB", str(db_path))
    assert verify("one-4", parse_decision("checking " + CALL)) == 1
    assert verify("one-4", parse_decision("checking " + CALL.replace("7", "8"))) == 0.5
    assert verify("one-6", parse_decision("done")) == 1
    assert verify("one-6", parse_decision("done " + CALL)) == 0
    with pytest.raises(KeyError):
        verify("one-2", parse_decision(CALL))


def test_selection(tmp_path: Path) -> None:
    """Prioritize variable rewards and cover tasks without repeating a trace."""
    path = tmp_path / "pool"
    profiles = {}
    with path.open("w") as stream:
        for key, task, trace, scores in [
            ("easy", "a", "1", [1, 1]),
            ("bad", "a", "1", [None, None]),
            ("hard", "a", "1", [0, 0]),
            ("mixed", "a", "1", [0, 0.5]),
            ("other", "b", "2", [0, 1]),
            ("long", "c", "3", [1, 0]),
        ]:
            profiles[key] = {"tokens": 30000 if key == "long" else 100, "scores": scores}
            print(
                json.dumps({"private": {"pivot_id": key, "task_id": task, "trace_id": trace, "kind": "mixed"}}),
                file=stream,
            )
    assert select(path, 2, 42, profiles, {}) == {"mixed", "other"}
    assert len(select(path, 3, 42, None, {})) == 3
    with pytest.raises(ValueError, match="selected 2"):
        select(path, 3, 42, profiles, {})
