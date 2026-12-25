"""Print a recorded case without contacting a model or network."""
import argparse
import json
from pathlib import Path

from agent import ROOT
from evaluate import read_jsonl


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["qwen","qwen32","llama"],default="qwen")
    parser.add_argument("--task",default="T01")
    parser.add_argument("--policy",default="typed")
    parser.add_argument("--budget",type=int,default=2)
    parser.add_argument("--start",default="controlled")
    parser.add_argument("--fault",default="pair",help="pair prints both indistinguishable timeouts")
    args=parser.parse_args()
    tasks={t["id"]:t for t in json.loads((ROOT/"tasks.json").read_text(encoding="utf-8"))}
    rows=read_jsonl(ROOT/"observed"/args.model/"trials.jsonl")
    print(tasks[args.task]["request"])
    faults=["timeout_before","timeout_after"] if args.fault=="pair" else [args.fault]
    for f in faults:
        matches=[r for r in rows if (r["task_id"],r["policy"],r["budget"],r["start"],r["fault"])==
                 (args.task,args.policy,args.budget,args.start,f)]
        if not matches:
            parser.error("No recorded cell matches this selection.")
        r=matches[0]
        print("\n",f)
        for h in r["history"]:
            print(h["source"],json.dumps(h["action"]),"=>",json.dumps(h["observation"]))
        print("claim:",r["claim"],"| actual:",r["score"]["actual"],"| strict success:",r["score"]["strict_success"])


if __name__=="__main__":
    main()
