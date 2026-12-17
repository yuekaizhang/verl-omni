#!/usr/bin/env bash
# Full Thinker training on single-decision audio histories. See README.md for the verifier contract.
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the Qwen3-Omni Instruct checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the converted Parquet file}"
: "${GRADER_MODULE:?Set GRADER_MODULE to an importable Python module with verify(record_id, candidate)}"
PROJECT_NAME=${PROJECT_NAME:-audio-pivot}
POLICY_BACKEND=${POLICY_BACKEND:-megatron}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-omni-grpo-$POLICY_BACKEND}
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/checkpoints/$PROJECT_NAME/$EXPERIMENT_NAME"}
export VERL_USE_EXTERNAL_MODULES=${VERL_USE_EXTERNAL_MODULES:+${VERL_USE_EXTERNAL_MODULES},}verl_omni

case "$POLICY_BACKEND" in
    megatron)
        export CUDA_DEVICE_MAX_CONNECTIONS=1
        backend_args=(
            --config-name omni_megatron_trainer
            trainer.v1.trainer_mode=omni_sync
            actor_rollout_ref.hybrid_engine=true
            actor_rollout_ref.model.model_type=omni_model
            actor_rollout_ref.model.use_remove_padding=false
            actor_rollout_ref.actor.use_rollout_log_probs=false
            actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
            actor_rollout_ref.actor.use_dynamic_bsz=false
            actor_rollout_ref.actor.optim.use_precision_aware_optimizer=true
            actor_rollout_ref.actor.optim.exp_avg_dtype=bf16
            actor_rollout_ref.actor.optim.exp_avg_sq_dtype=bf16
            actor_rollout_ref.actor.megatron.use_remove_padding=false
            actor_rollout_ref.actor.megatron.tensor_model_parallel_size=4
            actor_rollout_ref.actor.megatron.expert_model_parallel_size=8
            actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1
            actor_rollout_ref.actor.megatron.param_offload=true
            actor_rollout_ref.actor.megatron.optimizer_offload=true
            +actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=false
            +actor_rollout_ref.actor.megatron.override_transformer_config.freeze_language_model=false
            +actor_rollout_ref.actor.megatron.override_transformer_config.freeze_vision_model=true
            +actor_rollout_ref.actor.megatron.override_transformer_config.freeze_audio_model=true
            actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
            actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
            actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
            actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false
            actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
            actor_rollout_ref.rollout.checkpoint_engine.backend=naive
            actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256
            actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false
            actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
            algorithm.rollout_correction.bypass_mode=false
        )
        ;;
    fsdp2)
        backend_args=(
            actor_rollout_ref.model.enable_gradient_checkpointing=true
            actor_rollout_ref.model.use_remove_padding=true
            +actor_rollout_ref.model.override_config.freeze_modality_towers=true
            actor_rollout_ref.actor.strategy=fsdp2
            actor_rollout_ref.actor.use_dynamic_bsz=true
            actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240
            actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16
            actor_rollout_ref.actor.fsdp_config.param_offload=true
            actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
            actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true
            actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=10240
            +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode=ar
        )
        ;;
    *)
        echo "POLICY_BACKEND must be megatron or fsdp2" >&2
        exit 2
        ;;
esac

exec python3 -m verl_omni.trainer.main_omni "${backend_args[@]}" \
    "data.train_files=$TRAIN_FILE" \
    "data.val_files=${VAL_FILE:-$TRAIN_FILE}" \
    data.train_batch_size=8 \
    data.max_prompt_length=8192 \
    data.max_response_length=512 \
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
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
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
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=3 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=3 \
    "$@"
