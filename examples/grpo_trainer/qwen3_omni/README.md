# Audio pivot GRPO for Qwen3-Omni

Last updated 2026-12-17

A pivot ends just before one assistant generation. Each sample keeps the recordings, previous replies,
tool definitions, and receipts visible at that point. Rollout generates a single reply, a tool call,
or both. No tool is executed. Megatron-Core trains all Thinker language model parameters by default.
The audio and vision towers stay frozen. The recipe uses the Instruct checkpoint's default generation prompt.

## Inputs

Install the [GPU stack](../../../docs/start/install.md) with the audio, omni and fa2 extras. Run the
commands below from the repository root. Set `MODEL_PATH` to a local Qwen3-Omni-30B-A3B-Instruct
snapshot including `chat_template.json`.

For Megatron, first prepare a Thinker-only checkpoint in a **new directory**. The full Instruct
index mixes Thinker and Talker tensors in a single shard. Bridge exports only Thinker weights
and cannot finish strict export of that mixed shard. Keep the source available to all workers
because the converter symlinks complete Thinker shards. It rewrites only mixed shards.

```bash
python examples/grpo_trainer/qwen3_omni/prepare_thinker_checkpoint.py \
    --source "$MODEL_PATH" --output "$PWD/qwen3-omni-thinker"
export MODEL_PATH="$PWD/qwen3-omni-thinker"
```

The default policy also needs Transformer Engine, Megatron-Core and Megatron-Bridge with
Qwen3-Omni audio input and weight export support. See the [Megatron dependency notes](../../gspo_trainer/qwen3_omni/README.md#environment-and-data)
before selecting versions. The repository pins alone are insufficient. Set `POLICY_BACKEND=fsdp2`
to use FSDP2 with the standard GPU stack. The two backends use separate default checkpoint
directories. When setting `OUTPUT_DIR` manually, use a fresh directory for each backend.

The development stack used Bridge `c9451327`, Megatron-Core `d6679f488`, Transformer Engine
2.20.2 and PyTorch 2.14.0 (CUDA 13). It needed two local compatibility changes in verl
`f4fb2b63`. Use MCore's native activation checkpoint backward when `CheckpointFunction`
comes from `activation_policy`, and use the concrete V1 and V2 FSDP classes in wrapper type
checks since `FullyShardedDataParallel` is a factory. With Transformers 5.18, the development
Bridge also needed its unrelated MuseSpark registration disabled. These changes are external
to the launcher. Select a single cuDNN installation for both PyTorch and Transformer Engine.

### Multi-clip compatibility

Bridge must match each recording to its own contiguous run of audio placeholders. For example,
two recordings with 12 and 17 tokens need counts `[12, 17]`. Bridge `c9451327` computes one
count per batch row. In that revision's `modeling_qwen3_omni/thinker_model.py`, replace
`expected_audio_token_counts = (input_ids == self.audio_token_id).sum(dim=1)` in the audio-only
path with the following before running this recipe.

```python
mask = input_ids == self.audio_token_id
edges = torch.nn.functional.pad(mask.to(torch.int32), (1, 1)).diff(dim=1)
expected_audio_token_counts = (edges == -1).nonzero()[:, 1] - (edges == 1).nonzero()[:, 1]
```

This assumes a delimiter between clips, as emitted by the Instruct template. Combined video
and audio inputs are outside this recipe's scope.

### Input format

Provide one JSON object per line. Use a unique opaque record ID and local 16 kHz WAV paths accessible
to all workers. Replace the example paths with real recordings.

```json
{
  "public": {
    "record_id": "item-27",
    "messages": [
      {"role": "system", "content": "Help the caller locate their order."},
      {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "file:///data/first.wav"}}]},
      {"role": "assistant", "content": "What is the order number?"},
      {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "file:///data/second.wav"}}]}
    ],
    "audio_paths": ["/data/first.wav", "/data/second.wav"]
  },
  "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}}}}]
}
```

Use OpenAI-style `tool_calls` on historical assistant messages and `role="tool"` for receipts.
The converter checks recording order and stores one audio placeholder per clip. It renders each
row's tool schema into the system message using the checkpoint template. Keep reference answers
and transcripts in a separate lookup keyed by record ID.

## Scoring

Set `GRADER_MODULE` to a trusted Python module importable by every reward worker. Its
`verify(record_id, candidate)` function returns a finite score in [0, 1]. The candidate contains
`role`, visible `content`, and a `tool_calls` list. Each call has a function name and a decoded
arguments object. Invalid call syntax, empty replies and multiple calls score zero.
Verifier errors propagate. A leading reasoning block is removed before parsing and earns no bonus.

For a minimal synthetic test, save the following as `example_grader.py` in the repository root.
Replace it with a domain verifier for training. For example, compare tool names and arguments
against a schema-validated reference, judge visible speech separately, and average both scores
for a mixed target.

```python
def verify(record_id: str, candidate: dict) -> float:
    expected = {"item-27": {"name": "lookup", "arguments": {"id": 7}}}
    target = expected[record_id]
    calls = candidate["tool_calls"]
    return float(len(calls) == 1 and calls[0]["function"] == target and not candidate["content"])
```

## Run

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TRAIN_FILE="$PWD/train.parquet"
export GRADER_MODULE=example_grader
python examples/grpo_trainer/qwen3_omni/prepare_audio_pivots.py \
    --input train.jsonl --output "$TRAIN_FILE" --model "$MODEL_PATH"
bash examples/grpo_trainer/qwen3_omni/run_audio_pivot.sh
```

The default launch colocates a synchronous MCore policy (TP4, EP8, expert TP1) and vLLM-Omni
rollout (TP4) on eight GPUs. It uses one sequence per MCore microbatch in BSHD layout and
recomputes old log probabilities on the policy. The MCore recipe uses Transformer Engine's
precision-aware Adam with BF16 moments and FP32 gradient accumulation. On eight 80 GB H100s
the FP32 moments exhausted memory during the first optimizer step, even with optimizer offload.
Each of the three steps samples four completions
of up to 512 tokens for each of eight prompts. Provide at least 24 prompts within the 8,192-token
input budget. The trainer builds a validation loader, so the launcher reuses the input file
for that loader when `VAL_FILE` is unset.
Validation stays disabled. Set a held-out `VAL_FILE` before enabling it.

To try GSPO with the same group-relative advantages, append these Hydra overrides to the launch command.

```bash
actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
actor_rollout_ref.actor.clip_ratio_low=3e-4 \
actor_rollout_ref.actor.clip_ratio_high=4e-4 \
actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
```
