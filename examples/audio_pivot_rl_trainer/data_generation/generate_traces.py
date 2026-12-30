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
"""Simulate spoken tau2 conversations with OpenAI-compatible model services."""

import argparse
import io
import json
import os
from pathlib import Path
from uuid import uuid4

from openai import OpenAI


def client(role: str) -> OpenAI:
    """Keep each service's endpoint and credentials independent."""
    return OpenAI(base_url=os.environ[f"{role}_BASE_URL"], api_key=os.getenv(f"{role}_API_KEY", "unused"), timeout=180)


def record_turn(tts: OpenAI, asr: OpenAI, text: str, path: Path) -> str:
    """Transcribe the same mono waveform that the policy will hear."""
    import soundfile as sf
    from scipy.signal import resample_poly

    response = tts.audio.speech.create(
        model=os.environ["TTS_MODEL"], voice=os.getenv("TTS_VOICE", "alloy"), input=text, response_format="wav"
    )
    samples, rate = sf.read(io.BytesIO(response.content), always_2d=True)
    sf.write(path, resample_poly(samples.mean(axis=1), 16000, rate), 16000)
    with path.open("rb") as stream:
        return asr.audio.transcriptions.create(model=os.environ["ASR_MODEL"], file=stream).text


def simulate(domain: str, task, directory: Path, max_steps: int) -> dict:
    """Restore a fresh database and keep the caller's private scenario away from the teacher."""
    from tau2.data_model.message import ToolCall
    from tau2.registry import registry

    env = registry.get_env_constructor(domain)()
    initial = task.initial_state
    if initial:
        if initial.message_history:
            raise ValueError("Choose a task with no pre-existing conversation")
        env.set_state(initial.initialization_data, initial.initialization_actions, [])
    tools = [tool.openai_schema for tool in env.get_tools()]
    caller, teacher, tts, asr = map(client, ("CALLER", "TEACHER", "TTS", "ASR"))
    persona = [
        {
            "role": "system",
            "content": f"Play a customer in this scenario: {task.user_scenario}. "
            "Speak one turn at a time. Say only STOP when finished.",
        },
        {"role": "user", "content": "How can I help?"},
    ]
    policy = (
        "You are a customer service agent. Reply to the caller or make a single tool call. Follow this policy:\n"
        + env.get_policy()
    )
    history = [{"role": "system", "content": policy}]
    trace_id = uuid4().hex
    messages = history.copy()
    for step in range(max_steps):
        if history[-1]["role"] != "tool":
            user = (
                caller.chat.completions.create(model=os.environ["CALLER_MODEL"], messages=persona)
                .choices[0]
                .message.content
            )
            if not user or user.strip() == "STOP":
                break
            persona.append({"role": "assistant", "content": user})
            path = directory / f"{trace_id}-{step}.wav"
            transcript = record_turn(tts, asr, user, path)
            history.append({"role": "user", "content": transcript})
            messages.append({"role": "user", "content": user, "audio": path.name, "transcript": transcript})
        choice = teacher.chat.completions.create(
            model=os.environ["TEACHER_MODEL"], messages=history, tools=tools
        ).choices[0]
        if choice.finish_reason not in ("stop", "tool_calls"):
            break
        reply = choice.message.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True)
        calls = reply.get("tool_calls", [])
        if not calls and not reply.get("content"):
            break
        history.append(reply)
        messages.append(reply)
        if reply.get("content"):
            persona.append({"role": "user", "content": reply["content"]})
        for call in calls:
            function = call["function"]
            result = env.get_response(
                ToolCall(id=call["id"], name=function["name"], arguments=json.loads(function["arguments"]))
            )
            receipt = {"role": "tool", "tool_call_id": call["id"], "content": result.content}
            history.append(receipt)
            messages.append({**receipt, "error": result.error})
    return {"task_id": f"{domain}/{task.id}", "trace_id": trace_id, "tools": tools, "messages": messages}


def main() -> None:
    """Write portable traces with sibling WAV files."""
    from tau2.registry import registry

    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=("airline", "retail"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=30)
    args = parser.parse_args()
    tasks = registry.get_tasks_loader(args.domain)("train")
    args.output.mkdir(parents=True, mode=0o700)
    with (args.output / "traces.jsonl").open("x") as stream:
        for task in tasks[: args.tasks]:
            trace = simulate(args.domain, task, args.output, args.max_steps)
            print(json.dumps(trace), file=stream, flush=True)


if __name__ == "__main__":
    main()
