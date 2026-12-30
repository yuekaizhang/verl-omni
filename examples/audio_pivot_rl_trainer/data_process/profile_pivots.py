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
"""Sample fresh decisions from the local policy and retain only scores and lengths."""

import argparse
import json
from pathlib import Path
from typing import Any

from examples.audio_pivot_rl_trainer.qwen3_omni.prepare_audio_pivots import convert_record
from verl_omni.utils.reward_score.audio_pivot import grade_record, parse_decision


def render(record: dict, tokenizer: Any) -> dict:
    """Use the same tool preamble and recording order as the training converter."""
    import numpy as np
    import soundfile as sf

    row = convert_record(record, tokenizer, 0)
    for message in row["prompt"]:
        content = message["content"]
        message["content"] = (
            [{"type": "audio"} for _ in range(content.count("<audio>"))]
            if message["role"] == "user"
            else [{"type": "text", "text": content}]
        )
    prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
    clips = []
    for path in row["audios"]:
        audio, rate = sf.read(path, dtype="float32")
        if audio.ndim != 1 or rate != 16000 or not len(audio):
            raise ValueError("Expected nonempty mono 16 kHz WAV")
        clips.append((np.pad(audio, (0, -len(audio) % 160)), rate))
    if prompt.count("<|audio_pad|>") != len(clips):
        raise ValueError("Chat template dropped an audio placeholder")
    return {"prompt": prompt, "multi_modal_data": {"audio": clips}}


def main() -> None:
    """Record invalid and truncated completions separately from valid zero rewards."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.chat_template = json.loads((args.model / "chat_template.json").read_text())["chat_template"]
    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=args.tp,
        limit_mm_per_prompt={"audio": 35, "image": 0, "video": 0},
        skip_mm_profiling=True,
    )
    params = SamplingParams(n=args.samples, max_tokens=4096, temperature=0.6, top_p=0.95, top_k=20)
    with args.input.open() as stream, args.output.open("x") as out:
        for line in stream:
            record = json.loads(line)
            result = llm.generate([render(record, tokenizer)], params, use_tqdm=False)[0]
            scores = []
            for completion in result.outputs:
                if completion.finish_reason != "stop":
                    scores.append(None)
                    continue
                try:
                    decision = parse_decision(completion.text)
                except (ValueError, RecursionError):
                    scores.append(None)
                    continue
                scores.append(grade_record(record, decision))
            print(
                json.dumps(
                    {"id": record["public"]["record_id"], "tokens": len(result.prompt_token_ids), "scores": scores}
                ),
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    main()
