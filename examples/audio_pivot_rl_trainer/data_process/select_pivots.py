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
"""Sample one pivot per trace with task coverage and soft output-type quotas."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_scores(path: Path | None) -> dict:
    """Require a unique profile for every profiled ID."""
    scores = {}
    if path:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] in scores or not row["scores"] or any(s not in (None, 0, 0.5, 1) for s in row["scores"]):
                    raise ValueError("Duplicate ID or invalid profile")
                scores[row["id"]] = row
    return scores


def select(source: Path, count: int, seed: int, profiles: dict | None, baseline: dict) -> set[str]:
    """Round-robin tasks and rank candidates within each trace by difficulty and type deficit."""
    rng = random.Random(seed)
    tasks = defaultdict(lambda: defaultdict(list))
    seen = set()
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)["private"]
            key = row["pivot_id"]
            if key in seen:
                raise ValueError("Duplicate pivot ID")
            seen.add(key)
            priority = 0
            if profiles is not None:
                profile = profiles[key]
                scores = profile["scores"]
                valid = {s for s in scores if s is not None}
                if not valid or all(s == 1 for s in scores) or profile["tokens"] > 28672:
                    continue
                if len(valid) == 1:
                    priority = 1 if baseline and 1 in baseline[key]["scores"] else 2
            tasks[row["task_id"]][row["trace_id"]].append((priority, row["kind"], key))
    weights = {"pure_text": 0.30, "single_tool_call": 0.58, "mixed": 0.12}
    selected = set()
    used = Counter()
    while tasks and len(selected) < count:
        order = list(tasks)
        rng.shuffle(order)
        for task in order:
            traces = tasks[task]
            trace = rng.choice(list(traces))
            options = traces.pop(trace)
            if not traces:
                del tasks[task]
            rng.shuffle(options)
            _, kind, key = min(options, key=lambda x: (x[0], used[x[1]] - weights[x[1]] * (1 + len(selected))))
            selected.add(key)
            used[kind] += 1
            if len(selected) == count:
                break
    if len(selected) != count or count < 1:
        raise ValueError(f"Requested {count} pivots but selected {len(selected)}")
    return selected


def main() -> None:
    """Write selected records in source order, keeping histories out of the selection index."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.baseline and not args.profiles:
        parser.error("--baseline requires --profiles")
    keys = select(
        args.input,
        args.count,
        args.seed,
        load_scores(args.profiles) if args.profiles else None,
        load_scores(args.baseline),
    )
    with args.input.open() as stream, args.output.open("x") as out:
        for line in stream:
            if json.loads(line)["private"]["pivot_id"] in keys:
                out.write(line)


if __name__ == "__main__":
    main()
