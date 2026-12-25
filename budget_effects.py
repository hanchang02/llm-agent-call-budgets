"""Rebuild the fault-by-budget breakdown in Table 3 from archived path scores."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
MODELS = ("qwen", "qwen32", "llama")
POLICIES = ("retry", "typed", "bounded")
FAULTS = ("timeout_before", "timeout_after", "rate_limit", "invalid_argument")
HEADER = ("model", "policy", *FAULTS, "strict_change", "multiple_change")


def records(name):
    with (ROOT / "experiment" / "analysis" / name).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def breakdown():
    paths = [r for r in records("paths.csv") if r["arm"] == "original" and r["assigned"] in FAULTS]
    assert len(paths) == 1728
    core = {(r["model"], r["policy"], int(r["budget"])): r for r in records("core.csv")
            if r["budget"] in ("1", "2")}
    summary = []
    for model in MODELS:
        for policy in POLICIES:
            data = {(r["task"], r["assigned"], int(r["budget"])):r for r in paths
                    if r["model"] == model and r["policy"] == policy}
            tasks = sorted({k[0] for k in data})
            assert len(data) == 192 and len(tasks) == 24
            def count(t, f, b, flag="strict_success"):
                x = data[t,f,b][flag]
                assert x in ("True", "False")
                return int(x == "True")
            def change(t, f, flag="strict_success"):
                return count(t,f,2,flag) - count(t,f,1,flag)
            for b in (1,2):
                for key in ("strict_success", "multiple", "state_ok"):
                    n = sum(count(t, f, b, key) for t in tasks for f in FAULTS)
                    assert n == int(core[model,policy,b][key])
            gains = [sum(change(t,f) for t in tasks) for f in FAULTS]
            extra = sum(change(t,f,"multiple") for t in tasks for f in FAULTS)
            summary.append([model,policy,*gains,sum(gains),extra])
            if policy == "bounded":
                assert gains[0] == 24
                assert all(count(t,f,2,"state_ok") for t in tasks for f in FAULTS[:2])
                assert sum(all(count(t,f,2) for f in FAULTS[:2]) for t in tasks) == {
                    "qwen":20, "qwen32":18, "llama":24}[model]
            if policy == "typed":
                assert not any(all(count(t,f,2) for f in FAULTS[:2]) for t in tasks)
                if model == "llama":
                    gained = {t for t in tasks if change(t,FAULTS[0]) == 1}
                    lost = {t for t in tasks if change(t,FAULTS[1]) == -1}
                    assert gained == lost and len(gained) == 22
                    for t in gained:
                        for f in FAULTS[:2]:
                            assert all(count(t,f,b,"looked_up_first") for b in (1,2))
                        assert count(t,FAULTS[0],2,"write_after_empty")
                        assert count(t,FAULTS[1],2,"write_after_one")
                        assert count(t,FAULTS[1],2,"multiple")
                if model == "qwen":
                    assert all(count(t,FAULTS[0],2,"read_empty") and
                               not count(t,FAULTS[0],2,"write_after_empty") for t in tasks)
    return summary


def check():
    data = breakdown()
    with (ROOT / "table3.csv").open(encoding="utf-8",newline="") as fp:
        assert list(csv.reader(fp)) == [list(HEADER)] + [[str(x) for x in row] for row in data]
    print("\nTable 3. Changes in counts from B=1 to B=2")
    print(*HEADER)
    for row in data:
        print(*row)
    print("Verified paired Llama switches on the same 22 requests.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    check()
