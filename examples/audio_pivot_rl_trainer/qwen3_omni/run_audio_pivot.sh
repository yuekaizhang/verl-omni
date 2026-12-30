#!/usr/bin/env bash
# Full Thinker training on single-decision audio histories. See README.md for the verifier contract.
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the Qwen3-Omni checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the converted training Parquet}"
PROJECT_NAME=${PROJECT_NAME:-audio-pivot}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-omni-grpo}
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/checkpoints/$PROJECT_NAME/$EXPERIMENT_NAME"}
export VERL_USE_EXTERNAL_MODULES=${VERL_USE_EXTERNAL_MODULES:+${VERL_USE_EXTERNAL_MODULES},}verl_omni
if [[ -z ${GRADER_MODULE:-} ]]; then
    : "${PIVOT_DB:?Set PIVOT_DB to the private reference database}"
    export PIVOT_DB
    GRADER_MODULE=verl_omni.utils.reward_score.audio_pivot
fi
GPUS=${GPUS:-8}
ROLLOUT_TP=${ROLLOUT_TP:-4}
if [[ ! $GPUS =~ ^[1-9][0-9]*$ || ! $ROLLOUT_TP =~ ^[1-9][0-9]*$ ]] || (( GPUS % ROLLOUT_TP )); then
    echo "GPUS and ROLLOUT_TP must be positive integers with GPUS divisible by ROLLOUT_TP" >&2
    exit 2
fi
backend_args=(
    actor_rollout_ref.model.enable_gradient_checkpointing=true
    actor_rollout_ref.model.use_remove_padding=true
    +actor_rollout_ref.model.override_config.freeze_audio_tower=true
    +actor_rollout_ref.model.override_config.freeze_vision_tower=true
    actor_rollout_ref.actor.fsdp_config.use_orig_params=true
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.use_dynamic_bsz=true
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16
    actor_rollout_ref.actor.fsdp_config.param_offload=true
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode=ar
)
exec python3 -m verl_omni.trainer.main_omni "${backend_args[@]}" \
    "data.train_files=$TRAIN_FILE" \
    "data.val_files=${VAL_FILE:-$TRAIN_FILE}" \
    data.train_batch_size=8 \
    data.max_prompt_length=28672 \
    data.max_response_length=4096 \
    data.truncation=error \
    data.filter_overlong_prompts=true \
    data.custom_cls.path=pkg://verl_omni.utils.dataset.omni_rl_datasets \
    data.custom_cls.name=QwenOmniRLHFDataset \
    +data.mm_processor_kwargs.sampling_rate=16000 \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    actor_rollout_ref.model.lora_rank=0 \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.top_k=20 \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.enable_prefix_caching=false \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name=qwen3_omni_moe \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.max_num_seqs=8 \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=false \
    reward.reward_manager.source=register \
    reward.reward_manager.name=naive \
    reward.custom_reward_function.path=verl_omni/utils/reward_score/audio_pivot.py \
    reward.custom_reward_function.name=compute_score \
    "+reward.custom_reward_function.reward_kwargs.grader_module=$GRADER_MODULE" \
    trainer.val_before_train=false \
    trainer.test_freq=-1 \
    trainer.logger='["console"]' \
    "trainer.project_name=$PROJECT_NAME" \
    "trainer.experiment_name=$EXPERIMENT_NAME" \
    "trainer.default_local_dir=$OUTPUT_DIR" \
    "trainer.n_gpus_per_node=$GPUS" \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=null \
    "$@"
