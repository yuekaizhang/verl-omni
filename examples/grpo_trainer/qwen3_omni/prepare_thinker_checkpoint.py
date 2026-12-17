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
"""Build a Thinker-only safetensors index for strict Megatron-Bridge export."""

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"


def prepare_thinker_checkpoint(source: Path, output: Path) -> None:
    """Link complete Thinker shards and split shards shared with the audio decoder."""
    source = source.resolve()
    index = json.loads((source / INDEX).read_text())["weight_map"]
    expected = {key: name for key, name in index.items() if key.startswith("thinker.")}
    shards = sorted(set(expected.values()))
    if not shards or any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
        raise ValueError("Expected local Thinker safetensors shards")
    output.mkdir(parents=True, exist_ok=False)
    for path in source.iterdir():
        if path.is_file() and path.name != INDEX and path.suffix in {".json", ".jinja", ".txt", ".model"}:
            shutil.copyfile(path, output / path.name)

    weights = {}
    size = parameters = 0
    for number, name in enumerate(shards, 1):
        target = output / f"model-{number:05d}-of-{len(shards):05d}.safetensors"
        with safe_open(source / name, framework="pt") as shard:
            keys = [key for key in shard.keys() if key.startswith("thinker.")]
            for key in keys:
                if expected.get(key) != name:
                    raise ValueError(f"Unexpected Thinker key {key} in {name}")
                weights[key] = target.name
                tensor = shard.get_tensor(key)
                size += tensor.nbytes
                parameters += tensor.numel()
            if len(keys) == len(shard.keys()):
                target.symlink_to(source / name)
            else:
                save_file({key: shard.get_tensor(key) for key in keys}, target, metadata={"format": "pt"})
    if weights.keys() != expected.keys():
        raise ValueError("Missing Thinker weights in source shards")
    metadata = {"total_parameters": parameters, "total_size": size}
    (output / INDEX).write_text(json.dumps({"metadata": metadata, "weight_map": weights}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare_thinker_checkpoint(args.source, args.output)
