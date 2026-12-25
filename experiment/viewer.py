"""Build the self-contained trace viewer. Sent messages must match every recorded key."""
import hashlib
import json
from pathlib import Path
from agent import ROOT, packed
from audit import TASKS, NAMES, get_rows, triggered
from extensions import Instrument
from evaluate import Archive
from study import first_messages

def inspect_row(r, engine, pool):
    t = TASKS[r["task_id"]]
    calls=[]
    proxy=Instrument(engine,r["arm"])
    for c in r["calls"]:
        n=c["history_length"]
        if c["mode"]=="first":
            msg=first_messages(t)
            answer=engine.complete(msg,"first",1,0)
        else:
            hist=[{k:h[k] for k in ("action","observation")} for h in r["history"][:n]]
            answer=proxy.chat(t,hist,c["left"],c["mode"])
            msg=proxy.messages[-1]
        assert answer==c
        assert c["prompt_key"]==hashlib.sha256(packed([engine.meta,msg]).encode()).hexdigest()
        pk=c["prompt_key"]
        # Equal prompts can yield distinct replies on different runs. Keep each call's raw text.
        seen=pool.setdefault(pk,[len(pool),msg[1]["content"]])
        assert seen[1]==msg[1]["content"]
        assert msg[0]["content"]==engine.manifest["initial_system" if c["mode"]=="first" else "system"]
        calls.append([n,c["mode"],seen[0],c["raw"],c["input_tokens"],c["output_tokens"]])
    return dict(c=calls,h=r["history"],rows=r["rows"],claim=r["claim"],s=r["score"],
                triggered=triggered(r),switched=r.get("switched"))

def build(out,main_only=False):
    all_rows={}
    pool={}
    sys_prompts={}
    for m in NAMES:
        rows,_=get_rows(m,not main_only)
        orig=Archive(ROOT/"observed"/m)
        new=Archive(ROOT/"supplement"/m) if not main_only else None
        for k in ("system","initial_system"):
            assert sys_prompts.setdefault(k,orig.manifest[k])==orig.manifest[k]
        for r in rows:
            engine=new if r["arm"] in ("repeat","explicit","third") else orig
            key="/".join([m,r["arm"],r["task_id"],r["policy"],str(r["budget"]),r["fault"]])
            assert key not in all_rows
            all_rows[key]=inspect_row(r,engine,pool)
    index=[[k,v[1]] for k,v in pool.items()]
    assert len(all_rows)==(2664 if main_only else 3672)
    data=packed(dict(sys_prompts,pool=index,rows=all_rows,tasks=TASKS)).replace("<",r"\u003c")
    html=(ROOT/"trace_template.html").read_text(encoding="utf-8")
    assert html.count("%%INDEX%%")==1
    out.write_text(html.replace("%%INDEX%%",data),encoding="utf-8")
    print(len(all_rows),"verified traces and",len(pool),"distinct model prompt keys")

if __name__=="__main__":
    build(ROOT.parent/"A4_Replay.html")
