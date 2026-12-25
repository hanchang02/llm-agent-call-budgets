"""Checks for the controlled follow-up. No inference and no network needed."""
import unittest
from collections import Counter

import agent
from audit import TASKS, NAMES, T, filter_rows, get_rows, paired, pairs, summary, triggered
import extensions
from reservations import ReservationStore, initial_action
from evaluate import Archive

class ExtensionChecks(unittest.TestCase):
    def test_schedule(self):
        tasks=list(TASKS.values())
        cells=extensions.design(tasks)
        self.assertEqual(Counter(c[0] for c in cells),dict(repeat=96,explicit=96,third=144))
        self.assertEqual(len({(a,t["id"],f,p,b) for a,t,f,p,b in cells}),336)
        for a,t,f,p,b in cells:
            if a=="third":
                self.assertEqual(b,3)
                if p!="retry": self.assertEqual(f,"rate_limit")
            else:
                self.assertIn(f,T)
                self.assertEqual(p,"typed")
                self.assertIn(b,[1,2])

    def test_clock(self):
        for task in TASKS.values():
            store=ReservationStore()
            try:
                action=initial_action(task["goal"],"rate_limit")
                self.assertEqual(store.dispatch(action,"rate_limit")["retry_after"],3)
                for i in [2,1]:
                    self.assertEqual(store.dispatch(action)["retry_after"],i)
                    self.assertEqual(len(store.rows()),0)
                self.assertIn("receipt",store.dispatch(action))
                self.assertEqual(len(store.rows()),1)
            finally:
                store.db.close()

    def test_one_instruction_change(self):
        class Record:
            def complete(self, messages, *args): return messages
        t=TASKS["T01"]
        h=[dict(action=initial_action(t["goal"],T[0]),observation={"error":"TIMEOUT"})]
        for stage in ("decide","report","correct"):
            base=extensions.Instrument(Record(),"repeat").chat(t,h,2,stage)
            changed=extensions.Instrument(Record(),"explicit").chat(t,h,2,stage)
            self.assertEqual(base[0],changed[0])
            self.assertEqual(changed[1]["content"].count(extensions.LINE),int(stage=="decide"))
            self.assertEqual(changed[1]["content"].replace(extensions.LINE,""),base[1]["content"])

    def test_empty_and_nonempty_lookups(self):
        for num in (0,1):
            hist=[dict(action={"op":"create"},observation={"error":"TIMEOUT"}),
                  dict(action={"op":"status"},observation={"bookings":[{}]*num})]
            self.assertEqual(agent.planned("bounded",hist,0),"report")
            self.assertEqual(agent.planned("typed",hist,1),"decide")
            self.assertEqual(agent.planned("bounded",hist,1),"report" if num else {"op":"create"})

    def test_unknown_prompt_fails_closed(self):
        archive=Archive(agent.ROOT/"observed"/"qwen")
        with self.assertRaises(ValueError):
            archive.complete([{"role":"user","content":"Unseen diagnostic."}],"decide",1,1)

    def test_fixed_primary_and_diagnostics(self):
        expected={"qwen":[39,49,158],"qwen32":[48,140,151],"llama":[46,86,129]}
        for key in NAMES:
            rows,info=get_rows(key,False)
            base=lambda p:filter_rows(rows,"original",p,"both")
            self.assertEqual([summary(base(p))["strict_success"] for p in ["retry","typed","bounded"]],expected[key])
            self.assertEqual(len(paired(base("bounded"),base("typed"))),24)
            for p in ("typed","bounded","retry"):
                end=filter_rows(rows,"model_start",p,2)
                self.assertEqual(len(end),32)
                masked=[r for r in end if triggered(r) is False]
                self.assertEqual(len(masked),6 if key=="llama" else 0)
                self.assertEqual({r["task_id"] for r in masked},{"T08","T20"} if key=="llama" else set())
            if key=="llama":
                correction=summary(filter_rows(rows,"original","bounded","both",("invalid_argument",)))
                self.assertEqual([correction[k] for k in ("action_wrapper","inner_correct")],[36,30])
            if key=="qwen32":
                timed=summary(filter_rows(rows,"original","typed","both",("timeout_after",)))
                self.assertEqual((timed["multiple"],timed["duplicate"]),(48,46))
            alt=filter_rows(rows,"after_lookup","typed",2,T)
            self.assertEqual(sum(v["switched"] for v in alt),{"qwen":48,"qwen32":0,"llama":44}[key])
            self.assertEqual(pairs(alt)["both_strict_success"],{"qwen":20,"qwen32":0,"llama":22}[key])

    def test_fresh_pairs(self):
        for key in NAMES:
            data,archive=extensions.verify(key)
            for b in (1,2):
                left=filter_rows(data,"repeat","typed",b,T)
                right=filter_rows(data,"explicit","typed",b,T)
                self.assertEqual(len(paired(left,right)),24)
                for group in (left,right):
                    self.assertEqual(len(group),48)
                    self.assertEqual(sum(v for k,v in pairs(group).items() if k.endswith("_requests")),24)
                for a,c in zip(sorted(left,key=lambda r:(r["task_id"],r["fault"])),
                               sorted(right,key=lambda r:(r["task_id"],r["fault"]))):
                    self.assertEqual(a["history"][0],c["history"][0])
                    self.assertNotEqual(a["calls"][0]["prompt_key"],c["calls"][0]["prompt_key"])
            retry=filter_rows(data,"third","retry",3)
            self.assertEqual(len(retry),96)
            self.assertEqual(summary(retry)["state_ok"],48)
            for r in retry:
                self.assertEqual(len(r["calls"]),1)
                self.assertEqual(r["calls"][0]["mode"],"report")
                self.assertTrue(all(h["action"]==r["history"][0]["action"] for h in r["history"]))
                self.assertEqual(len(r["history"]),2 if r["fault"] in T else 4)

if __name__=="__main__":
    unittest.main()
