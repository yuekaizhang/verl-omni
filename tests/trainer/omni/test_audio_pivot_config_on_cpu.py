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
"""Compose both audio pivot policies through the actual Hydra entry point."""

import os
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf


@pytest.mark.parametrize("backend", ["megatron", "fsdp2"])
def test_audio_pivot_policy(backend):
    root = Path(__file__).parents[3]
    env = dict(
        os.environ,
        MODEL_PATH="/tmp/model",
        TRAIN_FILE="/tmp/train.parquet",
        GRADER_MODULE="example_grader",
        VLLM_LOGGING_STREAM="ext://sys.stderr",
    )
    env.pop("POLICY_BACKEND", None)
    if backend == "fsdp2":
        env["POLICY_BACKEND"] = backend
    result = subprocess.run(
        ["bash", "examples/grpo_trainer/qwen3_omni/run_audio_pivot.sh", "--cfg", "job", "--resolve"],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=180,
    )
    config = OmegaConf.create(result.stdout)
    policy = config.actor_rollout_ref
    assert policy.actor.strategy == backend
    assert policy.hybrid_engine
    assert policy.model.lora_rank == 0
    assert config.algorithm.adv_estimator == "grpo"
    assert config.trainer.v1.trainer_mode == "omni_sync"
    assert not config.trainer.val_before_train and config.trainer.test_freq == -1
    assert config.reward.custom_reward_function.reward_kwargs.grader_module == "example_grader"
    if backend == "fsdp2":
        assert policy.model.override_config.freeze_modality_towers
        return
    engine = policy.actor.megatron
    assert policy.model.model_type == "omni_model"
    assert engine.use_mbridge
    optimizer = policy.actor.optim
    assert optimizer.use_precision_aware_optimizer
    assert optimizer.exp_avg_dtype == optimizer.exp_avg_sq_dtype == "bf16"
    assert optimizer.main_grads_dtype == "fp32"
    assert not policy.model.use_remove_padding and not engine.use_remove_padding
    assert not policy.actor.use_dynamic_bsz and policy.actor.ppo_micro_batch_size_per_gpu == 1
    assert not policy.actor.use_rollout_log_probs and not config.algorithm.rollout_correction.bypass_mode
    assert policy.rollout.checkpoint_engine.backend == "naive"
    overrides = engine.override_transformer_config
    assert overrides.freeze_audio_model and overrides.freeze_vision_model
    assert not overrides.freeze_language_model
