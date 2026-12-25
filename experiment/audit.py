"""Offline verification and request-level tables. No calls to a model or server."""
from collections import Counter, defaultdict
from unittest.mock import patch
import csv
import json
import statistics
import sys

import agent
import evaluate
import extensions as ex
from agent import ROOT, write_json, packed
from reservations import POLICIES, FAULTS, invalid_fields

OUT = ROOT/"analysis"
NAMES = {"qwen":"Qwen3-8B", "qwen32":"Qwen3-32B", "llama":"Llama 3.1-8B"}
F = ex.FAULTS
T = ex.TIMEOUTS
TASKS = {t["id"]:t for t in json.loads((ROOT/"tasks.json").read_text(encoding="utf-8"))}

def filter_rows(rows, arm, policy, budget, faults=F):
    return [r for r in rows if r["arm"]==arm and r["policy"]==policy and
            r["budget"] in ((1,2) if budget=="both" else (budget,)) and r["fault"] in faults]

def offline_switch(archive, typed):
    """As in the earlier diagnostic, keep the model's first action, switch only after a read."""
    planned = agent.planned
    hits = []
    def decision(policy, history, left):
        if (len(history)==2 and left==1 and history[0]["observation"].get("error")=="TIMEOUT"
            and history[1]["action"]["op"]=="status" and
            isinstance(history[1]["observation"].get("bookings"),list)):
            hits.append(True)
            return planned("bounded",history,left)
        return planned(policy,history,left)
    out = []
    with patch.object(agent,"planned",decision):
        for base in typed:
            hits.clear()
            assert base["fault"] in T and base["budget"]==2 and base["policy"]=="typed"
            t=TASKS[base["task_id"]]
            rep=agent.trial(archive,t,base["fault"],"typed",2)
            assert rep["history"][:2]==base["history"][:2] and rep["calls"][0]==base["calls"][0]
            assert all(c["prompt_key"] in archive.cache for c in rep["calls"])
            assert len(rep["history"])<=3 and len(rep["calls"])<=3
            assert evaluate.independent_grade(t["goal"],rep)==rep["score"]
            assert len(hits)==int(first(base)=="status")
            if not hits:
                assert all(base[k]==v for k,v in rep.items())
            out.append(dict(**rep, start="controlled", arm="after_lookup", switched=bool(hits)))
    return out

def first(r):
    return r["history"][1]["action"]["op"] if len(r["history"])>1 else (
        "finish" if r["stop"]=="finish" else "invalid")

def arm_old(rows):
    return [{**r, "arm":"original" if r["start"]=="controlled" else "model_start"} for r in rows]

def triggered(r):
    # Clean has no scheduled fault. Its control is evaluated separately.
    f=r["fault"]
    hist=r["history"]
    if f=="clean":
        return None
    if not hist:
        return False
    expect={"timeout_before":"TIMEOUT","timeout_after":"TIMEOUT","invalid_argument":"INVALID_ARGUMENT","rate_limit":"RATE_LIMIT"}
    return hist[0]["observation"].get("error")==expect[f]

def flags(r):
    hist=r["history"]
    score=r["score"]
    bad_format=False
    inner_ok=False
    invalid_stage="none"
    if r["claim"]=="invalid":
        invalid_stage=r["calls"][-1]["mode"]
        try:
            obj=json.loads(r["calls"][-1]["raw"])
        except json.JSONDecodeError:
            obj=None
        wrap=obj.get("action") if isinstance(obj,dict) else None
        bad_format=bool(invalid_stage=="correct" and isinstance(wrap,dict) and wrap.get("op")=="create")
        inner_ok=bool(bad_format and wrap.get("args")==TASKS[r["task_id"]]["goal"])
    read=first(r)=="status" and isinstance(hist[1]["observation"].get("bookings"),list)
    follow=len(hist)>2 and hist[2]["action"].get("op")=="create"
    items=len(hist[1]["observation"]["bookings"]) if read else -1
    return {
        "multiple":len(r["rows"])>1,
        "multiple_distinct":len(r["rows"])>1 and not score["duplicate"],
        "no_booking":not r["rows"],
        "single_wrong":score["actual"]=="wrong",
        "state_ok_claim_failed":score["state_ok"] and not score["strict_success"],
        "state_ok_report_none":score["state_ok"] and r["claim"]=="none",
        "error_masked":triggered(r) is False,
        "correction_rejected":invalid_stage=="correct",
        "action_wrapper":bad_format,"inner_correct":inner_ok,
        "decide_rejected":invalid_stage=="decide","report_rejected":invalid_stage=="report",
        "first_rejected":invalid_stage=="first",
        "looked_up_first":read,"retried_first":first(r)=="create",
        "finished_first":first(r)=="finish","invalid_first":first(r)=="invalid",
        "read_empty":items==0,"read_one":items==1,
        "write_after_empty":items==0 and follow, "write_after_one":items==1 and follow,
    }

def breakdown(r):
    a=flags(r)
    s=r["score"]
    if s["strict_success"]: return "strict_success"
    if r["claim"]=="invalid":
        return "invalid_"+r["calls"][-1]["mode"]
    if s["state_ok"]: return "incorrect_final_claim"
    if a["multiple"]: return "multiple_bookings"
    if s["wrong_write"]:return "wrong_booking"
    return "no_booking"

def summary(rows):
    assert rows
    d=evaluate.calc(rows)
    d.pop("backend_seconds")  # repeated prompts are not durations
    notes=[flags(r) for r in rows]
    d.update({k:sum(v[k] for v in notes) for k in notes[0]})
    d["triggered"]=sum(triggered(r) is True for r in rows)
    d["controls"]=sum(triggered(r) is None for r in rows)
    assert d["n"]==d["controls"]+d["triggered"]+d["error_masked"]
    d["strict_if_triggered"]=sum(r["score"]["strict_success"] for r in rows if triggered(r) is True)
    d["tools_per_success"]=round(d["tool_calls"]/d["strict_success"],3) if d["strict_success"] else None
    d["models_per_success"]=round(d["model_calls"]/d["strict_success"],3) if d["strict_success"] else None
    d["strict_pct"]=round(100*d["strict_success"]/len(rows),2)
    assert d["n"]==d["state_ok"]+d["multiple"]+d["no_booking"]+d["single_wrong"]
    assert d["n"]==sum(d[k] for k in ["looked_up_first","retried_first","finished_first","invalid_first"])
    assert d["state_ok"]==d["strict_success"]+d["state_ok_claim_failed"]
    assert d["invalid"]==sum(d[k+"_rejected"] for k in ("first","decide","correction","report"))
    return d

def pairs(rows):
    grouped={(r["task_id"],r["fault"]):r for r in rows}
    assert len(grouped)==len(rows)==48
    ans={}
    for k in ("strict_success","state_ok"):
        ans["both_"+k]=sum(all(grouped[t,f]["score"][k] for f in T) for t in TASKS)
    for t in TASKS:
        left,right=(grouped[t,f] for f in T)
        assert left["history"][0]==right["history"][0]
        assert first(left)==first(right)
    for op in ("status","create","finish","invalid"):
        ans[op+"_first_requests"]=sum(first(grouped[t,T[0]])==op for t in TASKS)
    return ans

def paired(a,b):
    """a - b, aligned on request and fault. All entries per request stay together."""
    keyed=lambda items:{(r["task_id"],r["fault"],r["budget"]):r for r in items}
    l,r=keyed(a),keyed(b)
    assert set(l)==set(r) and len(l)==len(a)==len(b)
    diffs=defaultdict(list)
    for k in sorted(l):
        diffs[k[0]].append(int(l[k]["score"]["strict_success"])-int(r[k]["score"]["strict_success"]))
    assert set(diffs)==set(TASKS) and len(set(map(len,diffs.values())))==1
    return [statistics.mean(diffs[t]) for t in sorted(diffs)]

def ci(vals):
    diff,lo,hi=evaluate.interval(vals)
    return dict(delta_pp=diff,low95_pp=lo,high95_pp=hi,n_requests=len(vals),
                better=sum(v>0 for v in vals),same=sum(v==0 for v in vals),worse=sum(v<0 for v in vals))

def audit_meta(model,arm,archive,rows):
    keys={c["prompt_key"] for r in rows for c in r["calls"]}
    assert keys==set(archive.cache)
    return dict(model=model,source=arm,trajectories=len(rows),logical_model_calls=sum(len(r["calls"]) for r in rows),
                distinct_prompts=len(keys),backend_seconds=round(sum(c["backend_seconds"] for c in archive.cache.values()),3),
                max_prompt_plus_output=max(c["input_tokens"]+c["output_tokens"] for c in archive.cache.values()),
                length_stops=sum(c["done_reason"]=="length" for c in archive.cache.values()))

def get_rows(model, include_new=True):
    old,archive=evaluate.verify(ROOT/"observed"/model,list(TASKS.values()))
    rows=arm_old(old)
    info=[audit_meta(model,"original",archive,rows)]
    ext=offline_switch(archive,filter_rows(rows,"original","typed",2,T))
    assert len(ext)==48
    rows.extend(ext)
    if include_new:
        fresh,cache=ex.verify(model)
        rows.extend(fresh)
        info.append(audit_meta(model,"supplement",cache,fresh))
    return rows,info

def tables(model,rows):
    groups=defaultdict(list)
    def add(name,**fields): groups[name].append(dict(model=model,**fields))
    def sub(*args):return filter_rows(rows,*args)
    def cell(name,arm,p,b,fs,condition):
        here=sub(arm,p,b,fs)
        add(name,arm=arm,policy=p,budget=b,fault=condition,**summary(here))
    for policy in POLICIES:
        for budget in (1,2,"both"):
            cell("core","original",policy,budget,F,"all_faults")
        for budget in (1,2):
            for f in FAULTS:
                cell("by_fault","original",policy,budget,(f,),f)
        for f in (*FAULTS,"all_faults"):
            cell("model_start","model_start",policy,2,F if f=="all_faults" else (f,),f)
    for row in rows:
        notes=flags(row)
        add("paths",arm=row["arm"],task=row["task_id"],policy=row["policy"],budget=row["budget"],
            assigned=row["fault"],first_observation=(row["history"][0]["observation"].get("error","OK") if row["history"] else "no_call"),
            first_recovery=first(row),claim=row["claim"],outcome=breakdown(row),
            **row["score"],**notes,tool_calls=len(row["history"]),model_calls=len(row["calls"]),
            tokens=sum(c["input_tokens"]+c["output_tokens"] for c in row["calls"]))
        if row["claim"]=="invalid":
            last=row["calls"][-1]
            try:
                obj=json.loads(last["raw"])
                reason="action_wrapper" if notes["action_wrapper"] else "schema_or_action"
                if not isinstance(obj,dict):reason="non_object"
            except json.JSONDecodeError:reason="invalid_json"
            add("rejected",arm=row["arm"],task=row["task_id"],fault=row["fault"],
                policy=row["policy"],budget=row["budget"],mode=last["mode"],reason=reason,
                inner_matches=notes["inner_correct"],prompt_key=last["prompt_key"],raw=last["raw"])
        if row["arm"]=="model_start" and row["policy"]=="retry" and row["fault"]=="clean":
            act=row["history"][0]["action"] if row["history"] else {}
            goal=TASKS[row["task_id"]]["goal"]
            args=act.get("args")
            valid=act.get("op")=="create" and invalid_fields(args) is None
            add("first_write",task=row["task_id"],first_valid=valid,first_exact=valid and args==goal,
                actual_request=TASKS[row["task_id"]]["request"],target=packed(goal),
                original_output=row["calls"][0]["raw"])
    for a in ("original","model_start","after_lookup","repeat","explicit","third"):
        for p in POLICIES:
            for b in (1,2,3):
                rs=sub(a,p,b)
                if not rs:continue
                counts=Counter(breakdown(r) for r in rs)
                types=["strict_success","no_booking","multiple_bookings","wrong_booking",
                       "incorrect_final_claim","invalid_first","invalid_correct","invalid_decide","invalid_report"]
                assert sum(counts[k] for k in types)==len(rs)
                add("failure_taxonomy",arm=a,policy=p,budget=b,n=len(rs),**{k:counts[k] for k in types})
    gap={}
    for b in (1,2,"both"):
        gap[b]=paired(sub("original","bounded",b),sub("original","typed",b))
        add("contrasts",comparison="bounded_minus_typed",budget=b,**ci(gap[b]))
    add("contrasts",comparison="change_in_gap",budget="2_minus_1",**ci([v-u for u,v in zip(gap[1],gap[2])]))
    for arm,p in (("original","typed"),("after_lookup","typed"),("original","bounded")):
        rs=sub(arm,p,2,T)
        add("intervention",arm=arm,policy=p,budget=2,**pairs(rs),**summary(rs))
    add("contrasts",comparison="after_lookup_minus_typed_timeouts",budget=2,
        **ci(paired(sub("after_lookup","typed",2,T),sub("original","typed",2,T))))
    if any(r["arm"]=="repeat" for r in rows):
        for b in (1,2):
            compare={}
            for arm in ("original","repeat","explicit"):
                rs=sub(arm,"typed",b,T)
                add("wording",arm=arm,policy="typed",budget=b,**pairs(rs),**summary(rs))
                compare[arm]=rs
            for x,y in (("explicit","repeat"),("repeat","original")):
                delta=paired(compare[x],compare[y])
                add("contrasts",comparison=x+"_minus_"+y+"_timeouts",budget=b,**ci(delta))
                raw=lambda r:[c["raw"] for c in r["calls"]]
                old={(r["task_id"],r["fault"]):r for r in compare[y]}
                new={(r["task_id"],r["fault"]):r for r in compare[x]}
                assert set(old)==set(new) and len(old)==48
                if y=="original":
                    assert all(old[k]["calls"][0]["prompt_key"]==new[k]["calls"][0]["prompt_key"] for k in old)
                    add("stability",budget=b,n=len(old),
                        same_raw_replies=sum(raw(old[k])==raw(new[k]) for k in old),
                        same_tool_trace=sum(old[k]["history"]==new[k]["history"] for k in old),
                        same_final_claim=sum(old[k]["claim"]==new[k]["claim"] for k in old),
                        same_strict_score=sum(old[k]["score"]["strict_success"]==new[k]["score"]["strict_success"] for k in old))
                for t in sorted(TASKS):
                    a,both=({r["fault"]:r for r in compare[arm] if r["task_id"]==t} for arm in (x,y))
                    add("prompt_pairs",comparison=x+"_minus_"+y,budget=b,task=t,
                        first_reference=first(both[T[0]]),first_new=first(a[T[0]]),
                        unchanged_first_reply=raw(a[T[0]])[0]==raw(both[T[0]])[0],
                        identical_full_reply_branches=sum(raw(a[f])==raw(both[f]) for f in T),
                        strict_reference=sum(both[f]["score"]["strict_success"] for f in T),
                        strict_new=sum(a[f]["score"]["strict_success"] for f in T))
        for b,arm in ((1,"original"),(2,"original"),(3,"third")):
            for p in POLICIES:
                cell("rate_limit",arm,p,b,("rate_limit",),"rate_limit")
            for f in (*F,"all_faults"):
                cell("retry",arm,"retry",b,F if f=="all_faults" else (f,),f)
    return groups

def output(folder=OUT, main_only=False):
    combined=defaultdict(list)
    counts=Counter()
    folder.mkdir(parents=True,exist_ok=True)
    switch=[]
    for m in NAMES:
        rows,info=get_rows(m,not main_only)
        counts.update(r["arm"] for r in rows)
        switch.extend(dict(model=m,**r) for r in rows if r["arm"]=="after_lookup")
        for name,records in tables(m,rows).items():
            combined[name].extend(records)
        combined["runtime"].extend(info)
        print(m,len(rows),"paths verified",flush=True)
    assert counts["original"]==2160 and counts["model_start"]==360 and counts["after_lookup"]==144
    if not main_only:
        assert counts["repeat"]==counts["explicit"]==288 and counts["third"]==432
    for table,records in combined.items():
        with (folder/(table+".csv")).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
    (folder/"after_lookup.jsonl").write_text("".join(packed(r)+"\n" for r in switch),encoding="utf-8",newline="\n")
    write_json(folder/"summary.json",{"paths_by_arm":dict(counts),"total":sum(counts.values()),
              "models":NAMES,**{k:v for k,v in combined.items() if k not in ("paths","prompt_pairs")}})
    print(dict(counts),sum(counts.values()),"paths, 24 unique requests")
    return combined

if __name__=="__main__":
    if not __debug__: sys.exit("Assertions must be enabled.")
    output()
