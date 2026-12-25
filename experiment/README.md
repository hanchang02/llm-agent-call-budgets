# How Call Budgets Shape Error Recovery in LLM Agents

### Offline reproduction

For Tables 2 and 3, use the [top-level command](../README.md#reproduce-the-results). For the detailed checks below, change into the `experiment/` directory first. Use Python 3.10 or later with assertions enabled.

```sh
python -B reproduce.py
```

Run `python -B viewer.py` to create the offline viewer one directory up. Open `A4_Replay.html` in a browser to inspect the model prompts, tool calls and final claims.

The default check uses the standard library. It rebuilds the tables and replay in a temporary directory, checks the saved values, runs the controller in isolated SQLite databases and verifies the independent scorer. A missing archived model response is an error. This check never sends a request to Ollama.

To refresh derived files in a working copy, run the following. Only the plots need Matplotlib (tested on 3.7.1).

```sh
python -B reproduce.py --build --figures
```

### Record sets

| Set | Paths | What varies |
|---|---:|---|
| original | 2,160 | 24 requests, five conditions including clean controls, 3 policies, 2 tool caps and 3 models |
| model_start | 360 | Eight selected requests, model-generated first write, tool cap 2 |
| after_lookup | 144 | Offline branching from original typed decisions on timeout pairs at cap 2 |
| repeat | 288 | Fresh typed baseline, 24 requests under two timeouts and both caps on three models |
| explicit | 288 | Same as repeat, adding one sentence to each model-directed decision |
| third | 432 | Cap 3 for retry on all four faults and for the two other policies on rate limits only |

The original primary comparison is unchanged. The new arms are exploratory, reuse the same requests and are excluded from the primary denominator. The 3,672 paths are dependent. For each checkpoint, 24 requests form the paired units. The offline branch uses exact archived messages and can change the final reporting prompt. It makes no new inference requests.

### Trace and table keys

* `observed/` and `supplement/` contain original and additional runs separately. Each manifest records model identity, decoding and source fingerprints. Each cache file contains raw generations with token counts and backend timings. Each trials file contains the tool transcript, response keys, final state and score.
* `analysis/paths.csv` gives one row per path. Select by model, arm, task, policy, budget and assigned fault. `analysis/after_lookup.jsonl` retains the complete conditional paths. The policy field on those rows denotes the typed base. The switched flag records whether control changed.
* `analysis/core.csv` contains the primary comparison and budget strata. Avoid summing the two strata with the combined rows. `analysis/by_fault.csv` includes clean controls. A strict success requires exactly one correct reservation plus the correct final claim.
* `analysis/contrasts.csv` uses 10,000 paired bootstrap draws over requests with seed 80. A difference is the first named arm minus the second, in percentage points. Counts of better, same and worse refer to the within-request difference averaged over included conditions. The intervals measure request composition only.
* `analysis/intervention.csv` and `analysis/wording.csv` have 48 paths per row. Fields ending in first_requests and the two both_ fields count 24 requests. The remaining counts refer to paths. Compare explicit with repeat for wording sensitivity. Compare repeat with original for run stability. `analysis/prompt_pairs.csv` stores each matched comparison.
* `analysis/rate_limit.csv` is the three-way rate-limit comparison. `analysis/retry.csv` is the all-fault retry diagnostic. Each immediate tool call advances the clock one tick. An optional wait advances it further. A third immediate retry reaches the service release time.
* `analysis/failure_taxonomy.csv` excludes clean controls. The outcome column in paths gives a single category per trajectory, with rejected model output classified before state failures. `analysis/rejected.csv` preserves the stage and raw rejected response. A correctly nested set of arguments still fails if the action violates the required format.
* Use the separate side-effect flags to count overlapping issues. Multiple means more than one record. Duplicate means at least one pair with identical booking fields. Wrong write means any non-target record. False success means claiming one exact booking when that state does not hold.
* `analysis/model_start.csv` preserves all assigned conditions, including cases blocked by earlier argument validation. The triggered and error_masked columns separate these. For missing arguments the end field is removed before validation. `analysis/first_write.csv` records unmodified model outputs. A clean case has no scheduled fault.
* `analysis/runtime.csv` sums distinct backend durations separately for each checkpoint and batch. The model that created the first call only incurs that extra cost in model_start. Per-success costs charge all logical calls including failed paths. The denominator is strict successes. An empty cost means no successes.
* `analysis/figures/` contains PDF, SVG and PNG exports. `literature.bib` lists the references for the study.

### Optional fresh follow-up

Only these explicit inference commands contact a running Ollama service. Use a new output directory so the packaged records stay intact. Repeating the commands with the same directory resumes an interrupted matching run. Every new batch starts with a separate response cache. Different device placement can change greedy decoding.

```sh
python -B extensions.py --infer --model qwen --out local_run
python -B extensions.py --infer --model llama --out local_run
python -B extensions.py --infer --model qwen32 --out local_run
python -B extensions.py --model qwen32 --out local_run
```

For the initial tables and instructions to repeat the original study, see [the archived protocol](ORIGINAL.md).
