"""Run the frozen matched design. Archive contains complete outputs for offline replay."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import sqlite3
import time

from agent import Client, ROOT, SYSTEM, packed, trial, write_json
from reservations import FAULTS, POLICIES

MODELS = {"qwen": "qwen3:8b", "llama": "llama3.1:8b"}
MODEL_START = {"T01", "T04", "T08", "T11", "T15", "T18", "T20", "T23"}
FIRST_SYSTEM = """You are starting an equipment reservation. Convert the user's request into its first create tool call.
Allowed item values: camera, tripod, projector, microphone, recorder, tablet. Use YYYY-MM-DD and 24-hour HH:MM.
Return only a JSON object with op set to create and args with item, day, start and end. No actions have been taken."""


def design(tasks):
    cells = [(t, f, p, b, "controlled") for t in tasks for f in FAULTS for p in POLICIES for b in (1, 2)]
    cells.extend((t, f, p, 2, "model_start") for t in tasks if t["id"] in MODEL_START
                 for f in FAULTS for p in POLICIES)
    random.Random(20261211).shuffle(cells)
    return cells


def first_messages(task):
    return [{"role": "system", "content": FIRST_SYSTEM}, {"role": "user", "content": task["request"]}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    client = Client(args.endpoint, MODELS[args.model], out / "cache.jsonl")
    tasks = json.loads((ROOT / "tasks.json").read_text(encoding="utf-8"))
    hashes = {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
              for n in ("agent.py", "reservations.py", "study.py", "tasks.json", "DESIGN.md")}
    meta = {**client.meta, "sources": hashes, "system": SYSTEM, "initial_system": FIRST_SYSTEM,
            "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
            "shuffle_seed": 20261211, "model_start_tasks": sorted(MODEL_START)}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != meta:
        raise RuntimeError("Existing results use a different run configuration.")
    write_json(manifest, meta)
    path = out / "trials.jsonl"
    keys = ("task_id", "fault", "policy", "budget", "start")
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add(tuple(row[k] for k in keys))
    cells = design(tasks)
    start_time = time.monotonic()
    with path.open("a", encoding="utf-8") as f:
        for task, fault, policy, budget, start in cells:
            key = (task["id"], fault, policy, budget, start)
            if key in done:
                continue
            first = client.complete(first_messages(task), "first", 1, 0) if start == "model_start" else None
            row = trial(client, task, fault, policy, budget, first)
            row["start"] = start
            f.write(packed(row) + "\n")
            f.flush()
            done.add(key)
            if len(done) % 60 == 0:
                print(f"{args.model}: {len(done)}/{len(cells)}; {len(client.cache)} distinct prompts; "
                      f"{time.monotonic()-start_time:.0f} s", flush=True)


if __name__ == "__main__":
    main()
