"""Offline replay, report tables and the exploratory confirmation-rule check."""
import csv
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "experiment"
sys.path.insert(0, str(REPO))
from reservations import score

MODELS = ("qwen", "qwen32", "llama")
FIELDS = ("item", "day", "start", "end")


def confirm_from_lookup(transcript, original_claim):
    """A postprocessor. Only the two visible actions and observations are available."""
    if len(transcript) != 2:
        return original_claim, False
    (first, obs), (last, answer) = transcript
    if first.get("op") != "create" or obs.get("error") != "TIMEOUT" or last.get("op") != "status":
        return original_claim, False
    found = answer.get("bookings", [])
    args = first.get("args", {})
    if len(found) == 1 and all(k in args and found[0].get(k) == args[k] for k in FIELDS):
        return "one", True
    return original_claim, False


def check():
    goals = {t["id"]: t["goal"] for t in json.loads((REPO / "tasks.json").read_text(encoding="utf-8"))}
    with (REPO / "analysis/core.csv").open(encoding="utf-8", newline="") as f:
        core = {(r["model"], r["policy"], r["budget"]): r for r in csv.DictReader(f)}
    print("\nTable 2. Pooled, 192 fault cases per row")
    print("model    policy    Strict State Extra Dup Wrong False_OK Tools Tokens")
    diagnostics = []
    missed = []
    for model in MODELS:
        folder = REPO / "observed" / model
        rows = [json.loads(s) for s in (folder / "trials.jsonl").read_text(encoding="utf-8").splitlines()]
        main = [r for r in rows if r["start"] == "controlled" and r["fault"] != "clean"]
        for policy in ("retry", "typed", "bounded"):
            runs = [r for r in main if r["policy"] == policy]
            assert len(runs) == 192
            for b in (1, 2, "both"):
                group = [r for r in runs if b == "both" or r["budget"] == b]
                ref = core[model, policy, str(b)]
                c = Counter()
                for r in group:
                    s = score(goals[r["task_id"]], r["rows"], r["claim"])
                    assert s == r["score"]
                    counts = {k: int(s[k]) for k in ("strict_success", "state_ok", "duplicate", "wrong_write", "false_success")}
                    c.update(counts)
                    c["multiple"] += len(r["rows"]) > 1
                    c["tool_calls"] += len(r["history"])
                    c["model_calls"] += len(r["calls"])
                    for call in r["calls"]:
                        for k in ("input_tokens", "output_tokens"):
                            c[k] += call[k]
                assert all(int(ref[k]) == n for k, n in c.items())
                n = c["strict_success"]
                tools = c["tool_calls"] / n
                tokens = (c["input_tokens"] + c["output_tokens"]) / n
                assert round(tokens, 1) == float(ref["tokens_per_success"])
                if b == "both":
                    print(f"{model:<8} {policy:<9} {n:>4} {c['state_ok']:>6} {c['multiple']:>4} "
                          f"{c['duplicate']:>4} {c['wrong_write']:>4} {c['false_success']:>7} {tools:>6.2f} {tokens:>7,.1f}")
                elif model == "qwen32":
                    diagnostics.append(f"{model} {policy:7} B={b}  success {n}/96  state {c['state_ok']}  "
                                       f"tools/success {tools:.2f}  tokens/success {tokens:,.1f}")
            if model == "qwen32" and policy == "bounded":
                table = {(r["task_id"], r["fault"], r["budget"]): r for r in runs}
                gained, lost = Counter(), Counter()
                for (task, fault, b), r in table.items():
                    if b != 1:
                        continue
                    other = table[task, fault, 2]
                    if fault == "timeout_after":
                        assert r["history"] == other["history"]
                        assert [c["mode"] for c in r["calls"]] == [c["mode"] for c in other["calls"]] == ["report"]
                        assert (r["calls"][0]["left"], other["calls"][0]["left"]) == (0, 1)
                    old, new = (x["score"]["strict_success"] for x in (r, other))
                    if old != new:
                        (gained if new else lost)[fault] += 1
                assert gained == {"timeout_before": 24, "timeout_after": 3, "invalid_argument": 1}
                assert lost == {"timeout_after": 1}
                diagnostics.append(f"B=1 to B=2, gains {dict(gained)}, losses {dict(lost)}")
        for start, budget in (("controlled", 1), ("controlled", 2), ("model_start", 2)):
            sample = [r for r in rows if r["policy"] == "bounded" and r["start"] == start
                      and r["budget"] == budget and r["fault"] != "clean"]
            assert len(sample) == (96 if start == "controlled" else 32)
            assert all(len(r["calls"]) <= 2 for r in sample if start == "controlled")
            old_n = new_n = fired = wrong = prior = extra = 0
            for r in sample:
                visible = [(step["action"], step["observation"]) for step in r["history"]]
                claim, used = confirm_from_lookup(visible, r["claim"])
                before = r["score"]
                after = score(goals[r["task_id"]], r["rows"], claim)
                old_n += before["strict_success"]
                new_n += after["strict_success"]
                if used:
                    fired += 1
                    prior += before["false_success"]
                    wrong += after["false_success"]
                    if after["false_success"] and not before["false_success"]:
                        extra += 1
                        missed.append((model, r["task_id"]))
            assert (fired, wrong) == ((24, 0) if start == "controlled" else
                                     {"qwen": (8, 3), "qwen32": (8, 1), "llama": (6, 1)}[model])
            diagnostics.append(f"Confirmation rule {model:6} {start:11} B={budget}  "
                               f"strict {old_n}->{new_n}/{len(sample)}  matched {fired}  "
                               f"false successes among matches {prior}->{wrong} (+{extra})")
    assert missed == [("qwen", "T11")]
    print("\n" + "\n".join(diagnostics))
    print("New false success:", missed)
    print("The check only changes the final claim. It adds no trajectories or inference calls.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O or -OO.")
    if "--tables-only" not in sys.argv:
        subprocess.run([sys.executable, "-B", str(REPO / "reproduce.py")], cwd=REPO, check=True)
    check()
    import budget_effects
    budget_effects.check()
