# How Call Budgets Shape Error Recovery in LLM Agents

When the same timeout can hide either a missing write or a lost receipt, should a booking assistant re-submit or inspect the database? The 2,520 trajectories in the original study compare three policies under the same call limits. The table below uses the 24 controlled requests, four equally weighted faults and two budgets. It excludes clean controls; each policy has 192 trajectories per model.

| Model | Policy | Confirmed exactly once | Duplicates | False OK | Tokens per success |
|---|---|---:|---:|---:|---:|
| Qwen3 8B | retry | 39/192 | 48 | 27 | 2,209 |
| Qwen3 8B | typed | 49/192 | 0 | 1 | 2,321 |
| Qwen3 8B | bounded | 158/192 | 0 | 4 | 652 |
| Qwen3 32B | retry | 48/192 | 48 | 48 | 1,794 |
| Qwen3 32B | typed | 140/192 | 46 | 29 | 1,377 |
| Qwen3 32B | bounded | 151/192 | 0 | 3 | 682 |
| Llama 3.1 8B | retry | 46/192 | 48 | 54 | 1,746 |
| Llama 3.1 8B | typed | 86/192 | 24 | 33 | 2,136 |
| Llama 3.1 8B | bounded | 129/192 | 0 | 3 | 634 |

A success requires the requested record exactly once and a matching user-facing report. Tokens include all logical input and output tokens spent on successful or unsuccessful trajectories. Per-fault counts, logical calls and backend durations are in [the full table](results/failure_classes.csv). Request-paired bootstrap intervals, model-start comparisons, first decisions and distinct-call timing are in [the metrics](results/metrics.json). Qwen3 32B was added after the two 8B runs, using the same frozen inputs, policies and scoring code. The inference is real and fixed-decoding prompt-equivalent branches share responses.

## Verify the delivered experiment offline

From the directory containing this README, run the following commands using Python 3.10 or newer. No packages or network connection are required. The verifier checks the original input hashes and exact model-message keys, re-executes every tool action, and compares a second database-based scorer to the recorded labels.

```sh
python -B -m unittest discover -p test_environment.py
python -B evaluate.py
python -B replay.py --model qwen --task T01 --policy typed --budget 2
python -B replay.py --model llama --task T01 --policy bounded --budget 1
```

## Repeat inference with fresh outputs

Start an Ollama service that has the models named in the three manifests. Check the artifact digests before comparing a new run; a tag can change. These runs create local files. No external account is necessary.

```sh
python -B study.py --model qwen --out fresh/qwen
python -B study.py --model llama --out fresh/llama
python -B study_scale.py --model qwen32 --out fresh/qwen32
python -B evaluate.py --observed fresh --out fresh_results
```

The default service address is `http://127.0.0.1:11434`; use `--endpoint` for another authorized service. An interrupted run can resume in the same per-model directory under the same manifest. To draw the archived figure, install Matplotlib 3.7.1 and run `python -B make_figure.py` after the offline verifier.

## Contents

- `DESIGN.md` and `tasks.json` define the frozen design, 24 held-out inputs, and eight matched model-start requests. The six pilot tasks are outside this evaluation.
- `reservations.py` implements isolated SQLite tools, the clock, fault injection and state-based scoring. `agent.py` implements the hand-written controller. `study.py` drives the matched experiment; there is no agent framework.
- `observed/qwen/`, `observed/qwen32/` and `observed/llama/` each include a model/environment manifest, the unique raw generations and complete per-trajectory action and outcome logs. Initial and recovery prompts are reconstructible from these artifacts.
- `results/failure_classes.csv` contains both fine-grained cells and aggregate rows. Filter to a single aggregation level before summing counts.
- `results/qwen_scale.json` compares 32B with 8B on the same 192 fault and budget combinations per policy. Its intervals resample the 24 requests.
- `environment.txt` gives runtime dependencies. Only the optional figure requires a third-party Python library.

## Scope

All requests, inventory and bookings are synthetic. Status reads are immediately consistent. Creates do not deduplicate retries; the observed policies are conditional on those tool semantics. The one-call crossover is an exploratory reweighting of the two timeout cells under strict success as the objective. It does not estimate the real frequency of lost receipts.
