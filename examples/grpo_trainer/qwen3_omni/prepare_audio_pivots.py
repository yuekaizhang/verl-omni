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


def main() -> None:
    """Stream public JSONL histories into a training file without embedding waveforms."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.chat_template = json.loads((Path(args.model) / "chat_template.json").read_text())["chat_template"]
    with args.input.open() as stream:
        rows = (convert_record(json.loads(line), tokenizer, i) for i, line in enumerate(stream))
        first = pa.Table.from_pylist([next(rows)])
        with pq.ParquetWriter(args.output, first.schema) as writer:
            writer.write_table(first)
            batch = []
            for row in rows:
                batch.append(row)
                if len(batch) == 256:
                    writer.write_table(pa.Table.from_pylist(batch, schema=first.schema))
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=first.schema))


if __name__ == "__main__":
    main()
