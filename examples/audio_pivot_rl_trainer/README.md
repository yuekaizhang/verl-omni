# Audio Pivot RL for Qwen3-Omni

Last updated: 12/30/2026

Train a voice agent to make one decision at a time in a multi-turn conversation.
A **pivot** ends immediately before one assistant generation. The policy hears every
caller recording so far and sees the system policy, available tools, earlier replies,
calls and tool results. It can reply, call one tool, or do both.

For example, a caller asks about an order and then gives its number. At the first
pivot the agent should ask for the number. At the second it should call the lookup
tool. Only the third pivot includes the lookup result.

```mermaid
flowchart LR
    A["Caller asks about an order"] --> B["Agent asks for the number"]
    B --> C["Caller gives the number"] --> D["Agent calls lookup"]
    D --> E["Order details"] --> F["Agent explains the status"]
    A -.-> P["Pivot 1 · reply"]
    C -.-> Q["Pivot 2 · tool call"]
    E -.-> R["Pivot 3 · reply"]
```

## Workflow

```mermaid
flowchart TD
    subgraph synth["1. Generate voice traces"]
        Task["Task and initial database"] --> Caller["Simulated caller"]
        Caller --> TTS["Synthesize caller audio"] --> ASR["Transcribe audio"]
        ASR --> Teacher["Teacher LLM"]
        Teacher -->|Tool call| Env["Execute in task environment"]
        Env -->|Result| Teacher
        Teacher -->|Reply| Caller
    end
    Teacher -->|Episode complete| Trace["Saved conversation and recordings"]
    subgraph prep["2. Prepare decisions offline"]
        Trace --> Extract["Split by task and extract prefixes"]
        Extract --> Profile["Optional: sample and grade K responses"]
        Profile --> Select["Select diverse pivots"]
        Extract -->|Skip profiling| Select
    end
    Select --> Inputs["Selected prefixes with original caller audio"]
    subgraph train["3. Train with GRPO"]
        Inputs --> Policy["Qwen3-Omni Thinker"]
        Policy --> Sample["Generate fresh single-step responses"]
        Sample --> Grade["Grade speech and tool calls"]
        Grade --> Update["Update the policy"]
        Update --> Policy
    end
```

The teacher gets ASR text. The policy gets the WAVs. Only the simulator executes
tools. A successful API call indicates execution success and does not establish
that the teacher chose the right action. Audit the traces before training.

Run commands from the repository root. Set `WORK` to a fresh private directory on a
shared filesystem and set `MODEL_PATH` to a local Qwen3-Omni-30B-A3B-Thinking or
Instruct snapshot with `chat_template.json`. Install the
[training stack](https://github.com/verl-project/verl-omni/blob/main/docs/start/install.md)
with audio, omni and fa2 support, plus `jsonschema`, `openai` and `soundfile`.
Use `umask 077` to protect traces, scores and references.

* With selected pivot JSONL, go to **Export and train**.
* With saved traces and recordings, start at **Extract and select**.
* To build a dataset yourself, start below.

## Generate voice traces

Use a separate environment with [tau2-bench](https://github.com/sierra-research/tau2-bench)
and its data installed. Set `TAU2_DATA_DIR` to the benchmark data directory.
The example uses the retail or airline training split and supports tasks without
preloaded message history. Install `openai`, `soundfile` and `scipy` in this environment.

Point the clients at your own OpenAI-compatible endpoints. Replace the model names
with the aliases your servers expose. The teacher needs structured tool calls and
visible answers with reasoning separated from content. A text-only MoE model can
serve both roles. The speech services must support WAV synthesis and transcription.
Set each service's `<ROLE>_API_KEY` if authentication is required.

```bash
export TEACHER_BASE_URL=http://localhost:8000/v1 TEACHER_MODEL=tool-model
export CALLER_BASE_URL=http://localhost:8000/v1 CALLER_MODEL=tool-model
export TTS_BASE_URL=http://localhost:8001/v1 TTS_MODEL=tts TTS_VOICE=alloy
export ASR_BASE_URL=http://localhost:8002/v1 ASR_MODEL=asr
python -m examples.audio_pivot_rl_trainer.data_generation.generate_traces \
    --domain retail --tasks 32 --output "$WORK/retail"
```

Each row of `traces.jsonl` has `task_id`, globally unique `trace_id`, OpenAI
`tools` and chronological `messages` starting with a system policy. User messages
carry spoken `content` and an `audio` path relative to the JSONL file. Each tool
receipt carries `tool_call_id` and a Boolean `error`. Keep the WAVs beside the traces
when moving between machines. Extract again on the target filesystem.

## Extract and select

```bash
python -m examples.audio_pivot_rl_trainer.data_process.extract_pivots \
    "$WORK/retail/traces.jsonl" --output "$WORK/pool"
python -m examples.audio_pivot_rl_trainer.data_process.select_pivots \
    --input "$WORK/pool/train.jsonl" --count 16 --output "$WORK/selected.jsonl"
```

A stable task hash holds out about 5% for validation. Small pools may have no
validation rows. Extraction skips multi-call targets and calls without a matching
successful receipt, preserving those turns in later histories. Selection cycles
through tasks and samples at most one pivot per trace. It favors underrepresented
output types using soft targets of 30% speech, 58% tool and 12% mixed. Reduce
`--count` if too few traces survive.

### Optional difficulty profiling

For semantic speech scoring, set `JUDGE_BASE_URL`, `JUDGE_MODEL` and optionally
`JUDGE_API_KEY` in the profiling and reward worker environments. Use a trusted
endpoint because it receives history, reference and candidate text. Without
`JUDGE_MODEL`, the scorer uses exact text matching for smoke tests.

```bash
python -m examples.audio_pivot_rl_trainer.data_process.profile_pivots \
    --input "$WORK/pool/train.jsonl" --model "$MODEL_PATH" --tp 2 \
    --samples 8 --output "$WORK/scores.jsonl"
python -m examples.audio_pivot_rl_trainer.data_process.select_pivots \
    --input "$WORK/pool/train.jsonl" --profiles "$WORK/scores.jsonl" \
    --count 16 --output "$WORK/filtered.jsonl"
```

Profiling uses local vLLM and samples K responses per prefix. It expects at most
35 clips and inputs within the serving model's context. Selection excludes prompts
above 28,672 tokens, all-perfect groups and groups with no valid completions.
Within a trace it prioritizes varied valid rewards. Pass `--baseline` with a second
model's scores for the same IDs to prefer harder cases solved by that model among
constant-reward groups. To use the result, substitute `filtered.jsonl` below.

## Export and train

```bash
python -m examples.audio_pivot_rl_trainer.qwen3_omni.prepare_audio_pivots \
    --model "$MODEL_PATH" --train "$WORK/selected.jsonl" --output "$WORK/dataset"
export TRAIN_FILE="$WORK/dataset/train.parquet" PIVOT_DB="$WORK/dataset/refs.db"
bash examples/audio_pivot_rl_trainer/qwen3_omni/run_audio_pivot.sh trainer.total_training_steps=1
```

The converter reads `public.messages` with local `file://` audio URLs,
`public.audio_paths` in recording order, `public.record_id` and `tools`. The ID
must match `private.pivot_id`. Only the scorer reads `private.expect` and
`judge_messages` from the private SQLite index. Keep the index unchanged during
training. All workers need the same paths. To enable evaluation, add
`--validation "$WORK/pool/validation.jsonl"` at export, set `VAL_FILE` to
`$WORK/dataset/validation.parquet` and pass `trainer.test_freq=10`.

The launcher defaults to one epoch on eight GPUs with FSDP2, rollout TP 4,
eight prompts per batch and four samples per prompt. It freezes the audio and
vision towers. Allow 4,096 response tokens including reasoning. Use a complete
batch after length filtering. Set `GPUS` and `ROLLOUT_TP` for your hardware.
Use `--cfg job --resolve` to inspect the composed configuration before training.

Malformed or multiple calls score zero. Tool scores require a schema-valid call
matching the reference name and arguments. Mixed decisions average the tool and
speech scores. Reasoning earns no credit. To replace the training verifier,
set `GRADER_MODULE` to an importable module exposing `verify(record_id, candidate)`
returning a finite score in [0, 1]. The offline profiler uses the built-in scorer.
