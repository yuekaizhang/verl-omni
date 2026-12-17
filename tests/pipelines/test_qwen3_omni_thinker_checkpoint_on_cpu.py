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
"""Verify strict Thinker checkpoint preparation with a mixed output shard."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from examples.grpo_trainer.qwen3_omni.prepare_thinker_checkpoint import INDEX, prepare_thinker_checkpoint


def test_split_mixed_shard(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "thinker"
    (source / "config.json").write_text("{}")
    weights = {
        "thinker.a": "one.safetensors",
        "thinker.b": "two.safetensors",
        "talker.c": "two.safetensors",
        "code2wav.d": "three.safetensors",
    }
    (source / INDEX).write_text(json.dumps({"weight_map": weights}))
    save_file({"thinker.a": torch.ones(2)}, source / "one.safetensors")
    save_file({"thinker.b": torch.zeros(3), "talker.c": torch.ones(1)}, source / "two.safetensors")
    save_file({"code2wav.d": torch.ones(1)}, source / "three.safetensors")
    prepare_thinker_checkpoint(source, output)
    index = json.loads((output / INDEX).read_text())
    assert index["metadata"] == {"total_size": 20, "total_parameters": 5}
    assert set(index["weight_map"]) == {"thinker.a", "thinker.b"}
    assert (output / index["weight_map"]["thinker.a"]).is_symlink()
    split = load_file(output / index["weight_map"]["thinker.b"])
    assert list(split) == ["thinker.b"]
    assert torch.equal(split["thinker.b"], torch.zeros(3))
    assert "talker.c" in load_file(source / "two.safetensors")
    assert (output / "config.json").read_text() == "{}"
    with pytest.raises(FileExistsError):
        prepare_thinker_checkpoint(source, output)
