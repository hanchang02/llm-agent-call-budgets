"""Exploratory follow-up. Isolated from the original fixed study, no public APIs."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import random
import sqlite3
import time

import agent
import evaluate
from agent import ROOT, Client, packed, write_json

MODELS = ("qwen", "llama", "qwen32")
TIMEOUTS = ("timeout_before", "timeout_after")
FAULTS = (*TIMEOUTS, "rate_limit", "invalid_argument")
SEED = 20261215
NEW = ROOT / "supplement"
LINE = "Reporting your final claim is free and does not consume a tool call. "
EXPERIMENTS = {
    "repeat": "Fresh original typed prompt, both timeouts, B1 and B2.",
    "explicit": "Insert one sentence before the decision instruction. All other prompts unchanged.",
    "third": "Unchanged retry at B3 on all four faults. Also run both alternatives at B3 on rate limits only."
}

def design(tasks):
    cells = [(arm, t, f, "typed", b) for t in tasks for f in TIMEOUTS
             for b in (1, 2) for arm in ("repeat", "explicit")]
    cells.extend(("third", t, f, p, 3) for t in tasks for f in FAULTS
                 for p in (("retry", "typed", "bounded") if f == "rate_limit" else ("retry",)))
    random.Random(SEED).shuffle(cells)
    return cells

def identity(row):
    return tuple(row[k] for k in ("arm", "task_id", "fault", "policy", "budget"))

def here(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()

def spec(model):
    old = evaluate.Archive(ROOT / "observed" / model)
    files = list(old.manifest["sources"]) + ["extensions.py"]
    assert all(here(k) == v for k,v in old.manifest["sources"].items())
    assert old.meta["options"] == agent.OPTIONS and old.manifest["system"] == agent.SYSTEM
    return {**old.meta, "sources": {f:here(f) for f in files},
            "system": agent.SYSTEM, "seed_order": SEED, "arms":EXPERIMENTS,
            "insert_before_decision": LINE, "prompt_cache": "fresh within supplement per checkpoint",
            "tasks":24, "scope":"exploratory", "controlled_start":True}

class Instrument(Client):
    """Inherit the original message builder. Only decision messages can change."""
    def __init__(self, backend, arm):
        self.backend = backend
        self.arm = arm
        self.messages = []

    def complete(self, messages, mode, left, history_length):
        suffix = "Select your next action."
        if self.arm == "explicit" and mode == "decide":
            s = messages[1]["content"]
            assert s.endswith(suffix) and LINE not in s
            messages[1]["content"] = s[:-len(suffix)] + LINE + suffix
        self.messages.append(messages)
        return self.backend.complete(messages, mode, left, history_length)

def execute(client, cell):
    arm, task, fault, policy, budget = cell
    proxy = Instrument(client, arm)
    row = agent.trial(proxy, task, fault, policy, budget)
    assert len(row["calls"]) <= budget + 1 and len(row["history"]) <= budget + 1
    assert evaluate.independent_grade(task["goal"], row) == row["score"]
    return dict(arm=arm, start="controlled", **row), proxy.messages

def generate(model, base, endpoint):
    tasks = json.loads((ROOT/"tasks.json").read_text(encoding="utf-8"))
    plan = spec(model)
    dest = base / model
    dest.mkdir(parents=True, exist_ok=True)
    gen = Client(endpoint, plan["model"], dest/"cache.jsonl")
    if not all(gen.meta[k] == plan[k] for k in gen.meta):
        raise ValueError("Checkpoint or runtime changed. Refusing to mix runs.")
    meta = dict(plan, python=platform.python_version(), sqlite=sqlite3.sqlite_version)
    manifest = dest/"manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding="utf-8")) == meta
    else:
        write_json(manifest, meta)
    cells = design(tasks)
    file = dest/"trials.jsonl"
    prior = evaluate.read_jsonl(file) if file.exists() else []
    assert len(prior) <= len(cells)
    if prior:
        archive = evaluate.Archive(dest)
        for row, cell in zip(prior, cells):
            assert execute(archive, cell)[0] == row
    start = time.monotonic()
    print(model, len(prior), "of", len(cells), "completed before this session", flush=True)
    with file.open("a", encoding="utf-8") as out:
        for i,cell in enumerate(cells[len(prior):],len(prior)+1):
            row, _ = execute(gen, cell)
            out.write(packed(row) + "\n")
            out.flush()
            if i % 12 == 0 or i == 1:
                print(model, i, "/", len(cells), len(gen.cache), "unique prompts",
                      round(time.monotonic()-start,1), "seconds", flush=True)
    verify(model,base)
    print(model, "verified", flush=True)

def verify(model, base=NEW):
    dest = base / model
    archive = evaluate.Archive(dest)
    for k,v in spec(model).items():
        assert archive.manifest[k] == v, (k, model)
    tasks = json.loads((ROOT/"tasks.json").read_text(encoding="utf-8"))
    rows = evaluate.read_jsonl(dest/"trials.jsonl")
    cells = design(tasks)
    assert len(rows) == len(cells) == len({identity(r) for r in rows}) == 336
    keys = set()
    for row,cell in zip(rows,cells):
        replay, msgs = execute(archive, cell)
        assert replay == row
        assert len(msgs) == len(row["calls"])
        for msg, call in zip(msgs, row["calls"]):
            assert (LINE in msg[1]["content"]) == (row["arm"] == "explicit" and call["mode"] == "decide")
            keys.add(call["prompt_key"])
    assert keys == set(archive.cache) and len(keys) == len(evaluate.read_jsonl(dest/"cache.jsonl"))
    lookup = {identity(r):r for r in rows}
    for key,r in lookup.items():
        arm,t,f,p,b = key
        if f == "timeout_before":
            other = lookup[arm,t,"timeout_after",p,b]
            assert r["history"][0] == other["history"][0]
            if p == "typed":
                assert r["calls"][0] == other["calls"][0]
    return rows, archive

if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--out", type=Path, default=NEW)
    parser.add_argument("--infer", action="store_true")
    args = parser.parse_args()
    if args.infer:
        generate(args.model, args.out, args.endpoint)
    else:
        rows, cache = verify(args.model, args.out)
        print(args.model, len(rows), "paths,", len(cache.cache), "unique replies")
