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
"""Check scalar optimizer metrics before trainer-side NumPy reduction."""

from types import SimpleNamespace

import pytest
import torch
from verl.utils import tensordict_utils as tu

from verl_omni.workers.engine_workers import TrainingWorker


@pytest.mark.parametrize("grad_norm", [torch.tensor(2.5), 2.5])
def test_grad_norm_is_a_host_scalar(grad_norm):
    worker = SimpleNamespace(
        device_name="cpu",
        engine=SimpleNamespace(get_data_parallel_group=lambda: None),
        flops_counter=None,
    )
    output = TrainingWorker._postprocess_output(
        worker,
        {"loss": [0.5], "metrics": {"grad_norm": grad_norm}},
        global_token_num=None,
        delta_time=1.0,
        forward_only=False,
        images_seqlens=None,
    )
    metrics = tu.get(output, "metrics")
    assert isinstance(metrics["grad_norm"], float)
    assert metrics["grad_norm"] == 2.5
