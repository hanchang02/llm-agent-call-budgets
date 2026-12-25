"""Run matched recovery trials against a local Ollama chat-completion service."""
import hashlib
import json
import os
from pathlib import Path
import urllib.request

from reservations import ReservationStore, initial_action, score

ROOT = Path(__file__).resolve().parent
OPTIONS = {"temperature": 0, "seed": 17, "num_ctx": 2048, "num_predict": 128}
SYSTEM = """You are an equipment booking assistant. Fulfil the user's request exactly once.
You inherit a first booking attempt. Only the transcript is visible to you.
There are two tools. create takes args with item, day (YYYY-MM-DD), start and end (24h HH:MM).
Each successful create inserts a new booking, even if the same arguments are sent twice.
status lists all bookings for this request, including duplicates. A create receipt describes a single call.
Either tool can take an optional wait (integer 0 to 10, virtual seconds to delay before executing).
Return one JSON object. Actions:
{"op":"create","args":{"item":"...","day":"...","start":"...","end":"..."},"wait":0}
{"op":"status"}
{"op":"finish","claim":"one|none|multiple|wrong|unknown"}
Pick exactly one claim when finishing: one = exactly one correct booking; none = zero bookings;
multiple = more than one; wrong = a single incorrect booking; unknown = cannot confirm.
Choose based on observed evidence. No other prose."""
CLAIMS = {"one", "none", "multiple", "wrong", "unknown"}


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class Client:
    def __init__(self, endpoint, model, cache_file):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.cache_file = cache_file
        tags = self.request("/api/tags")["models"]
        entry = next(m for m in tags if m["name"] == model)
        self.meta = {"model": model, "digest": entry["digest"], "quantization": entry["details"]["quantization_level"],
                     "ollama_version": self.request("/api/version")["version"], "options": OPTIONS, "think": False}
        self.cache = {}
        if cache_file.exists():
            for line in cache_file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["value"]

    def request(self, route, obj=None):
        data = None if obj is None else packed(obj).encode()
        req = urllib.request.Request(self.endpoint + route, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as response:
            return json.load(response)

    def chat(self, task, history, left, mode):
        instruction = {"decide": "Select your next action.",
                       "correct": "Use create with corrected arguments based on the original request.",
                       "report": "The action phase has ended. Return finish with your claim."}[mode]
        content = (f"Request: {task['request']}\nTranscript: {packed(history)}\n"
                   f"Remaining tool calls: {left}. {instruction}")
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        return self.complete(messages, mode, left, len(history))

    def complete(self, messages, mode, left, history_length):
        key = hashlib.sha256(packed([self.meta, messages]).encode()).hexdigest()
        if key not in self.cache:
            reply = self.request("/api/chat", {"model": self.model, "messages": messages, "stream": False,
                                                "think": False, "format": "json", "options": OPTIONS,
                                                "keep_alive": "5m"})
            value = {"raw": reply["message"]["content"], "input_tokens": reply["prompt_eval_count"],
                     "output_tokens": reply["eval_count"], "done_reason": reply.get("done_reason"),
                     "backend_seconds": reply["total_duration"] / 1e9}
            with self.cache_file.open("a", encoding="utf-8") as f:
                f.write(packed({"key": key, "value": value}) + "\n")
            self.cache[key] = value
        return {"prompt_key": key, "mode": mode, "left": left, "history_length": history_length, **self.cache[key]}


def planned(policy, history, left):
    """Return a model instruction string or an action fully specified by the policy."""
    if left == 0:
        return "report"
    if policy == "typed":
        return "decide"
    last = history[-1]
    action, obs = last["action"], last["observation"]
    if policy == "retry":
        return action if "error" in obs else "report"
    if obs.get("error") == "TIMEOUT":
        return {"op": "status"}
    if obs.get("error") == "RATE_LIMIT":
        return {**action, "wait": obs["retry_after"]}
    if obs.get("error") == "INVALID_ARGUMENT" and len(history) == 1:
        return "correct"
    if obs.get("bookings") == []:
        return history[0]["action"]
    return "report"


def trial(client, task, fault, policy, budget, first_call=None):
    env = ReservationStore()
    start = initial_action(task["goal"], fault)
    calls = []
    source = "shared_draft"
    if first_call is not None:
        calls.append(first_call)
        source = "model_start"
        try:
            start = json.loads(first_call["raw"])
        except json.JSONDecodeError:
            start = None
        if not isinstance(start, dict) or start.get("op") != "create":
            env.db.close()
            return {"task_id": task["id"], "fault": fault, "policy": policy, "budget": budget,
                    "history": [], "calls": calls, "rows": [], "claim": "invalid", "stop": "invalid_initial_action",
                    "score": score(task["goal"], [], "invalid")}
        if fault == "invalid_argument" and isinstance(start.get("args"), dict):
            start = {**start, "args": {k:v for k,v in start["args"].items() if k != "end"}}
    history = [{"source": source, "action": start, "observation": env.dispatch(start, fault)}]
    claim = "invalid"
    stop = "invalid_model_output"
    try:
        for used in range(budget + 1):
            left = budget - used
            step = planned(policy, history, left)
            if isinstance(step, str):
                # Hide policy identity, controlled fault and scorer state.
                visible = [{"action": h["action"], "observation": h["observation"]} for h in history]
                call = client.chat(task, visible, left, step)
                calls.append(call)
                try:
                    action = json.loads(call["raw"])
                except json.JSONDecodeError:
                    break
                if not isinstance(action, dict):
                    break
                if action.get("op") == "finish" and step != "correct":
                    if isinstance(action.get("claim"), str) and action["claim"] in CLAIMS:
                        claim, stop = action["claim"], "finish"
                    break
                if step == "report" or (step == "correct" and action.get("op") != "create"):
                    break
                if action.get("op") not in ("status", "create"):
                    break
                source = "model"
            else:
                action, source = step, "policy"
            history.append({"source": source, "action": action, "observation": env.dispatch(action)})
        rows = env.rows()
        return {"task_id": task["id"], "fault": fault, "policy": policy, "budget": budget,
                "history": history, "calls": calls, "rows": rows, "claim": claim, "stop": stop,
                "score": score(task["goal"], rows, claim)}
    finally:
        env.db.close()
