"""Offline replay, independent state grading and request-paired analyses; standard library only."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics

from agent import Client, ROOT, packed, trial, write_json
from reservations import FAULTS, POLICIES
from study import MODELS, design, first_messages


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class Archive(Client):
    def __init__(self, path):
        self.manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        # Client.complete builds a request before the offline guard rejects a missing key.
        self.model = self.manifest["model"]
        self.meta = {k:self.manifest[k] for k in ("model", "digest", "quantization", "ollama_version", "options", "think")}
        self.cache = {v["key"]:v["value"] for v in read_jsonl(path / "cache.jsonl")}

    def request(self, *args):
        raise ValueError("Prompt has no archived response; offline replay failed.")


def independent_grade(goal, row):
    target = tuple(sorted(goal.items()))
    bookings = Counter(tuple(sorted((k,v) for k,v in b.items() if k != "id")) for b in row["rows"])
    total = sum(bookings.values())
    single = total == bookings[target] == 1
    facts = "multiple" if total > 1 else "one" if single else "wrong" if total else "none"
    claim = row["claim"]
    return dict(state_ok=single, claim_matches_state=claim==facts, strict_success=single and claim=="one",
                duplicate=any(n>1 for n in bookings.values()), wrong_write=total>bookings[target],
                false_success=claim=="one" and not single, uncertain=claim=="unknown", actual=facts)


def verify(path, tasks):
    archive = Archive(path)
    for name, expected in archive.manifest["sources"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen input changed: {name}")
    rows = read_jsonl(path / "trials.jsonl")
    lookup = {t["id"]:t for t in tasks}
    want = {(t["id"],f,p,b,s) for t,f,p,b,s in design(tasks)}
    got = set()
    for row in rows:
        i,f,p,b,s = (row[k] for k in ("task_id","fault","policy","budget","start"))
        assert (i,f,p,b,s) not in got
        got.add((i,f,p,b,s))
        task = lookup[i]
        initial = archive.complete(first_messages(task), "first", 1, 0) if s=="model_start" else None
        replay = trial(archive, task, f, p, b, initial)
        assert {**replay,"start":s} == row, (i,f,p,b,s)
        assert independent_grade(task["goal"], row) == row["score"]
        assert len(row["history"]) <= b+1 and len(row["calls"]) <= b+1+(s=="model_start")
    assert got == want
    paired = {(r["task_id"],r["policy"],r["budget"],r["start"],r["fault"]):r for r in rows}
    for (*key, fault), a in paired.items():
        if fault!="timeout_before":
            continue
        b = paired[(*key,"timeout_after")]
        assert a["history"][:1] == b["history"][:1]
        if key[1]=="typed" and a["history"]:
            offset = int(key[3]=="model_start")
            assert a["calls"][offset]["prompt_key"] == b["calls"][offset]["prompt_key"]
    return rows, archive


def calc(rows):
    calls = [c for r in rows for c in r["calls"]]
    counts = {k:sum(r["score"][k] for r in rows) for k in ("strict_success","state_ok","duplicate","wrong_write",
              "false_success","uncertain","claim_matches_state")}
    n = counts["strict_success"]
    inp, out = (sum(c[k] for c in calls) for k in ("input_tokens","output_tokens"))
    return dict(n=len(rows), **counts, invalid=sum(r["claim"]=="invalid" for r in rows),
                tool_calls=sum(len(r["history"]) for r in rows), model_calls=len(calls),
                input_tokens=inp, output_tokens=out, tokens_per_success=round((inp+out)/n,1) if n else None,
                backend_seconds=round(sum(c["backend_seconds"] for c in calls),2))


def interval(diffs):
    rng = random.Random(80)
    values = sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(10000))
    return [round(100*x,1) for x in (statistics.mean(diffs), values[249], values[9749])]


def summarize(rows, archive):
    table = []
    for start in ("controlled","model_start"):
        for policy in POLICIES:
            for budget in ((1,2,"both") if start=="controlled" else (2,)):
                subset = [r for r in rows if r["start"]==start and r["policy"]==policy and budget in (r["budget"],"both")]
                for f in (*FAULTS,"faults"):
                    group = [r for r in subset if r["fault"]==f or (f=="faults" and r["fault"]!="clean")]
                    table.append(dict(start=start,policy=policy,budget=budget,fault=f,**calc(group)))
    primary = [r for r in rows if r["start"]=="controlled" and r["fault"]!="clean"]
    by = defaultdict(lambda:defaultdict(list))
    for r in primary:
        by[r["task_id"]][r["policy"]].append(r["score"]["strict_success"])
    ci = interval([statistics.mean(v["bounded"])-statistics.mean(v["typed"]) for v in by.values()])
    decisions = []
    for budget in (1,2):
        subset = [r for r in primary if r["policy"]=="typed" and r["budget"]==budget and r["fault"]=="timeout_before"]
        first = Counter()
        empty = acted = fixed = 0
        for r in subset:
            hist = r["history"]
            op = hist[1]["action"]["op"] if len(hist)>1 else "finish" if r["stop"]=="finish" else "invalid"
            first[op] += 1
            if op=="status" and hist[1]["observation"].get("bookings")==[] and budget==2:
                empty+=1
                acted+=int(len(hist)>2 and hist[2]["action"]["op"]=="create")
                fixed+=r["score"]["strict_success"]
        found = [r for r in primary if r["policy"]=="typed" and r["fault"]=="timeout_after" and
                 r["budget"]==budget==2 and len(r["history"])>=2 and
                 r["history"][1]["action"]["op"]=="status" and
                 len(r["history"][1]["observation"].get("bookings",[]))==1]
        redundant = sum(len(r["history"])>2 and r["history"][2]["action"]["op"]=="create" for r in found)
        decisions.append(dict(budget=budget,first=dict(first),empty_with_room=empty,
                              wrote_next=acted,strict_after_empty=fixed,one_with_room=len(found),
                              wrote_after_one=redundant))
    generated = {r["task_id"]:r["calls"][0]["raw"] for r in rows if r["start"]=="model_start"}
    start_comparison = {}
    for policy in POLICIES:
        matched = [r for r in rows if r["task_id"] in generated and r["budget"]==2 and
                   r["policy"]==policy and r["fault"]!="clean"]
        start_comparison[policy] = {s:calc([r for r in matched if r["start"]==s])
                                    for s in ("controlled","model_start")}
    original_ok = sum(r["score"]["state_ok"] for r in rows if r["start"]=="model_start" and
                      r["fault"]=="clean" and r["policy"]=="retry" and len(r["history"])==1)
    # Descriptive reweighting of existing one-call timeout cells; no fitted parameters.
    def wins(policy, fault):
        cell = [r for r in primary if (r["budget"], r["policy"], r["fault"]) == (1, policy, fault)]
        return sum(r["score"]["strict_success"] for r in cell)
    retry_edge = wins("retry","timeout_before") - wins("bounded","timeout_before")
    check_edge = wins("bounded","timeout_after") - wins("retry","timeout_after")
    crossing = retry_edge / (retry_edge + check_edge) if retry_edge + check_edge else None
    return dict(table=table,paired_gain_pp=ci,timeout_decisions=decisions,start_comparison=start_comparison,
                one_call_crossing=crossing,
                initial_exact=original_ok,initial_tasks=len(generated),unique_calls=len(archive.cache),
                measured_inference_seconds=round(sum(c["backend_seconds"] for c in archive.cache.values()),2),
                total=calc(rows))


def compare_qwen_sizes(small, large):
    """Pair results by request, fault and budget; resample the 24 whole requests."""
    def outcomes(rows, policy):
        return {(r["task_id"],r["fault"],r["budget"]): int(r["score"]["strict_success"])
                for r in rows if r["start"]=="controlled" and r["fault"]!="clean" and r["policy"]==policy}

    comparisons = {}
    for policy in POLICIES:
        left, right = outcomes(small,policy), outcomes(large,policy)
        assert left.keys() == right.keys() and len(left)==192
        by_task = defaultdict(list)
        for key, success in left.items():
            by_task[key[0]].append(right[key]-success)
        gain, low, high = interval([statistics.mean(d) for _,d in sorted(by_task.items())])
        comparisons[policy] = {"cells":len(left),"qwen8_confirmed":sum(left.values()),
                               "qwen32_confirmed":sum(right.values()),"difference_pp":gain,
                               "paired_request_interval_95_pp":[low,high]}
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed",type=Path,default=ROOT/"observed")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    tasks=json.loads((ROOT/"tasks.json").read_text(encoding="utf-8"))
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    result = {}
    tags = {**MODELS, "qwen32": "qwen3:32b"}
    qwen_rows = {}
    for model, tag in tags.items():
        rows, archive = verify(args.observed/model,tasks)
        if archive.manifest["model"] != tag:
            raise ValueError(f"Expected {tag} in archive {model}")
        result[model] = summarize(rows, archive)
        if model in ("qwen","qwen32"):
            qwen_rows[model] = rows
        print(model,len(rows),"verified; paired gain and 95% interval:",result[model]["paired_gain_pp"])
    write_json(out/"metrics.json",result)
    write_json(out/"qwen_scale.json",compare_qwen_sizes(qwen_rows["qwen"],qwen_rows["qwen32"]))
    table = [dict(model=k,**v) for k,m in result.items() for v in m["table"]]
    with (out/"failure_classes.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__=="__main__":
    main()
