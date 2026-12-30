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
"""Extract single-generation targets without exposing transcripts or future receipts."""

import argparse
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path


def extract(trace: dict, root: Path) -> Iterator[dict]:
    """Keep rejected actions in history so the agent can learn to recover."""
    history, judge, audios = [], [], []
    messages = trace["messages"]
    for i, msg in enumerate(messages):
        role = msg["role"]
        if role == "user":
            path = (root / msg["audio"]).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError("Expected a recording under the trace directory")
            audios.append(str(path))
            history.append({"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": path.as_uri()}}]})
            judge.append({"role": "user", "content": msg["content"]})
            continue
        if role == "assistant" and audios:
            calls = msg.get("tool_calls") or []
            speech = (msg.get("content") or "").strip()
            valid = not calls and bool(speech)
            if len(calls) == 1 and i + 1 < len(messages):
                receipt = messages[i + 1]
                valid = (
                    receipt["role"] == "tool"
                    and receipt.get("tool_call_id") == calls[0]["id"]
                    and receipt.get("error") is False
                )
            if valid:
                key = f"{trace['trace_id']}-{i}"
                kind = "mixed" if calls and speech else "single_tool_call" if calls else "pure_text"
                yield {
                    "public": {"record_id": key, "messages": history.copy(), "audio_paths": audios.copy()},
                    "private": {
                        "pivot_id": key,
                        "task_id": trace["task_id"],
                        "trace_id": trace["trace_id"],
                        "kind": kind,
                        "expect": msg,
                    },
                    "judge_messages": judge.copy(),
                    "tools": trace["tools"],
                }
        visible = {k: v for k, v in msg.items() if k in {"role", "content", "tool_calls", "tool_call_id"}}
        history.append(visible)
        judge.append(visible)


def main() -> None:
    """Assign all repeats of a task to the same split."""
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-percent", type=int, choices=range(101), default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, mode=0o700)
    with (args.output / "train.jsonl").open("x") as train, (args.output / "validation.jsonl").open("x") as val:
        for path in args.traces:
            with path.open() as stream:
                for line in stream:
                    trace = json.loads(line)
                    bucket = int(hashlib.sha256(trace["task_id"].encode()).hexdigest(), 16) % 100
                    for record in extract(trace, path.parent):
                        print(json.dumps(record), file=val if bucket < args.validation_percent else train)


if __name__ == "__main__":
    main()
