# Audio pivot GRPO for Qwen3-Omni

Last updated 2026-12-17

A pivot ends just before one assistant generation. Each sample keeps the recordings, previous replies,
tool definitions, and receipts visible at that point. Rollout generates a single reply, a tool call,
or both. No tool is executed. The full Thinker language model trains with FSDP2, with the audio and
vision towers frozen. This recipe uses the Instruct checkpoint's default generation prompt.

## Inputs

Install the [GPU stack](../../../docs/start/install.md) with the audio, omni and fa2 extras. Run the
commands below from the repository root. Set `MODEL_PATH` to a local Qwen3-Omni-30B-A3B-Instruct
snapshot including `chat_template.json`.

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

The defaults request eight GPUs, eight prompts per step, four completions per prompt and three
training steps. Provide at least 24 prompts within the 8,192-token input budget. The trainer builds
a validation loader, so the launcher reuses the input file for that loader when `VAL_FILE` is unset.
Validation stays disabled. Set a held-out `VAL_FILE` before enabling it.

To try GSPO with the same group-relative advantages, append these Hydra overrides to the launch command.

```bash
actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
actor_rollout_ref.actor.clip_ratio_low=3e-4 \
actor_rollout_ref.actor.clip_ratio_high=4e-4 \
actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
```
