# How Call Budgets Shape Error Recovery in LLM Agents

Does a larger call budget change which recovery policy works best? In a simulated equipment booking service, the answer depended on the model. **On Qwen3-32B, bounded repair went from 62 to 89 successes out of 96 when a second tool call became available. Typed error feedback stayed at 70.** With one call left, both policies produced 70 correct database states. Bounded repair then denied eight bookings that the tool had confirmed.

## Reproduce the results

From the repository root, run the following command with Python 3.10 or later and assertions enabled.

```sh
python -B verify_paper.py
```

The command runs ten tests, reconstructs prompts, replays the tool calls in isolated SQLite databases and checks the scores against the saved records. It prints Tables 2 and 3 and verifies the additional analysis of final claims. Missing model responses fail the check. The offline run uses only the Python standard library. No GPU, network connection or API key is needed.

For a quick look at the saved numbers, run `python -B verify_paper.py --tables-only`. To collect new model responses, follow the [inference instructions](experiment/ORIGINAL.md#repeat-inference-with-fresh-outputs) and [follow-up protocol](experiment/README.md#optional-fresh-follow-up). Offline replay tests the recorded decisions and their consequences. Fresh inference may yield different decisions.

## The comparison

Each of the [24 held-out requests](experiment/tasks.json) encounters four faults under each policy and budget. A write can time out before or after it commits, hit a rate limit or lack a required argument. The two timeouts look identical to the agent. A lookup reveals whether the write committed, but a missing write still requires another tool call.

After the shared first attempt, a budget of B allows **B tool calls and B + 1 model calls**. Both caps and the budget shown to the model change together. A success requires exactly one correct database record and an accurate final reply. Each numeric entry below counts successes out of 96. Clean controls are excluded.

| Model | Tool calls left | Plain retry | Typed error feedback | Bounded repair |
|---|---:|---:|---:|---:|
| Qwen3-8B | 1 | 18 | 6 | 68 |
| Qwen3-8B | 2 | 21 | 43 | 90 |
| Qwen3-32B | 1 | 24 | 70 | 62 |
| Qwen3-32B | 2 | 24 | 70 | 89 |
| Llama 3.1-8B | 1 | 23 | 43 | 54 |
| Llama 3.1-8B | 2 | 23 | 43 | 75 |

An unchanged total can hide different decisions. With typed error feedback, Llama recovered 22 more timeouts before the write and lost 22 after it. The changes occurred on the same 22 requests. [Table 3](table3.csv) separates these effects. Its last column tracks the change in cases with extra records, which can overlap with other failures.

## Inspect a trace

This example prints both timeouts for one request. Change `typed` to `bounded` or `retry` to compare the decisions.

```sh
python -B experiment/replay.py --model qwen32 --task T01 --policy typed --budget 2
```

For a step-by-step browser view, run `python -B experiment/viewer.py` and open the resulting `A4_Replay.html` locally. The viewer shows the prompts, raw model outputs, tool calls, database rows and scores. All requests and records are synthetic.

## Evidence and methods

| Question | Files |
|---|---|
| What was fixed before evaluation? | [Design](experiment/DESIGN.md), [held-out inputs and targets](experiment/tasks.json), [environment](experiment/environment.txt) |
| How are actions chosen and checked? | [Controller and prompts](experiment/agent.py), [tools and faults](experiment/reservations.py), [evaluation](experiment/evaluate.py), [audit](experiment/audit.py) |
| Which checkpoints and responses were used? | [Original runs](experiment/observed), [additional runs](experiment/supplement). Each model directory includes a manifest, a response cache and a trial log. |
| What did each success cost? | [Primary counts and cost per success](experiment/analysis/core.csv), [per-fault measures](experiment/analysis/by_fault.csv), [runtime](experiment/analysis/runtime.csv) |
| What went wrong? | [Failure taxonomy](experiment/analysis/failure_taxonomy.csv), [individual paths and side effects](experiment/analysis/paths.csv), [rejected responses](experiment/analysis/rejected.csv) |
| How stable were the results? | [Paired contrasts](experiment/analysis/contrasts.csv), [prompt wording](experiment/analysis/wording.csv), [repeated runs](experiment/analysis/stability.csv), [lookup intervention](experiment/analysis/intervention.csv) |
| How were the tables checked? | [Budget differences](budget_effects.py), [verification and final-claim analysis](verify_paper.py), [field definitions and commands](experiment/README.md) |

The primary grid contains 1,728 fault paths and 432 clean controls. Follow-up runs and replay branches bring the total to 3,672 paths. These paths reuse the same 24 requests. The intervals use 10,000 paired resamples of whole requests (seed 80) and describe variation in request mix. Inference used greedy decoding with seed 17. Per-success costs include failed paths.

### A limit of the final-claim check

After a timeout, a lookup may return exactly one row matching the submitted item, date and times. In a separate analysis we changed only the final claim to `one` in those cases. On Qwen3-32B the counts rose to 70/96 and 95/96 with controlled first submissions. These adjusted counts are excluded from the main comparison.

When the model generated the first submission, the same rule could confirm the wrong request. In Qwen3-8B case T11, the stored booking ended at 16:50. The user had asked for 17:00. The lookup confirmed what the system had stored, while the grader also checked what the user wanted. The experiment assumes that completed writes are immediately visible to the lookup.

Developed for the Fall 2026 Natural Language Processing course at The Chinese University of Hong Kong, Shenzhen (Track A4).
