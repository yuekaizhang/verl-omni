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
"""Convert single-decision voice histories to the QwenOmniRLHFDataset schema."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse


def convert_record(record: dict, tokenizer: Any, index: int) -> dict:
    """Keep media in speaker order and give the reward worker only an opaque reference."""
    public = record["public"]
    messages = public["messages"]
    if not messages or messages[0]["role"] != "system":
        raise ValueError("Expected a system message with the conversation policy")
    prompt = []
    audios = []
    for message in messages:
        role = message["role"]
        content = message.get("content") or ""
        if role == "user":
            if not isinstance(content, list) or not content:
                raise ValueError("Each user turn requires audio")
            for block in content:
                if block["type"] != "audio_url":
                    raise ValueError("User turns must contain only recordings")
                uri = urlparse(block["audio_url"]["url"])
                if uri.scheme != "file" or uri.netloc or not uri.path.startswith("/"):
                    raise ValueError("Expected a local file URI")
                audios.append(unquote(uri.path))
            content = "<audio>" * len(content)
        elif role in {"system", "assistant", "tool"}:
            if not isinstance(content, str):
                raise ValueError(f"Expected text for {role}")
            if role == "system" and record["tools"]:
                # Single-turn rollout has no per-row tools argument. Render the model's native preamble once.
                rendered = tokenizer.apply_chat_template(
                    [message], tools=record["tools"], tokenize=False, add_generation_prompt=False
                )
                prefix, suffix = "<|im_start|>system\n", "<|im_end|>\n"
                if not rendered.startswith(prefix) or not rendered.endswith(suffix):
                    raise ValueError("Unexpected Qwen system template")
                content = rendered[len(prefix) : -len(suffix)]
            for call in message.get("tool_calls") or []:
                function = call["function"]
                args = function["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                payload = json.dumps({"name": function["name"], "arguments": args}, ensure_ascii=False)
                content += ("\n" if content else "") + f"<tool_call>\n{payload}\n</tool_call>"
            if any(marker in content for marker in ("<audio>", "<image>", "<video>", "<|audio_pad|>")):
                raise ValueError("Unexpected media placeholder in text")
        else:
            raise ValueError(f"Unknown role {role}")
        prompt.append({"role": role, "content": content})
    if not audios or audios != public["audio_paths"]:
        raise ValueError("Audio order differs from the source manifest")
    return {
        "data_source": "audio_pivot",
        "prompt": prompt,
        "audios": audios,
        "reward_model": {"style": "rule", "ground_truth": public["record_id"]},
        "extra_info": {"index": index},
    }


def export_file(source: Path, output: Path, tokenizer: Any, db: sqlite3.Connection) -> None:
    """Stream selected rows and reject ID collisions across splits."""
    from itertools import islice

    import pyarrow as pa
    import pyarrow.parquet as pq

    def rows():
        with source.open() as stream:
            for index, line in enumerate(stream):
                record = json.loads(line)
                row = convert_record(record, tokenizer, index)
                key = row["reward_model"]["ground_truth"]
                private = record["private"]
                if private["pivot_id"] != key:
                    raise ValueError("Inconsistent pivot ID")
                reference = {
                    "private": {"expect": private["expect"]},
                    "tools": record["tools"],
                    "judge_messages": record["judge_messages"],
                }
                db.execute("INSERT INTO refs VALUES (?,?)", (key, json.dumps(reference)))
                yield row

    iterator = rows()
    batch = list(islice(iterator, 256))
    if not batch:
        raise ValueError(f"No selected records in {source}")
    schema = pa.Table.from_pylist(batch).schema
    with pq.ParquetWriter(output, schema) as writer:
        while batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
            batch = list(islice(iterator, 256))


def main() -> None:
    """Create a new dataset directory and a shared, private grader index."""
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.chat_template = json.loads((args.model / "chat_template.json").read_text())["chat_template"]
    args.output.mkdir(mode=0o700, parents=True)
    with closing(sqlite3.connect(args.output / "refs.db")) as db, db:
        db.execute("CREATE TABLE refs(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        export_file(args.train, args.output / "train.parquet", tokenizer, db)
        if args.validation:
            export_file(args.validation, args.output / "validation.parquet", tokenizer, db)


if __name__ == "__main__":
    main()
