# SkillState with Python replay

This package preserves the Python-comparison SkillState pipeline from
[`273f6019`](https://github.com/alex-jojo/3/commit/273f60192ed16e4c02049fff9c2dc28ad364c9f4).
The source, prompts and regression tests live in this
directory so the replay protocol can be used independently of changes to the
parent package. The projection imports the shared benchmark trajectory reader
from the `algorithm` package.

## Replay protocol

1. Project public training trajectories into pre-action conditions, events and
   observed effects. Group the records by effect and event. Python counts all
   observed pre-action condition values and missing entries. The author model
   uses those counts and the member records to write the L1 card.
2. Propose one JSON policy per instance from all its L1 cards. Each rule records
   its event scope, pre-action condition, predicted result and evidence.
3. For every public historical action, match the recorded event to the rules'
   event scopes. The author model returns applicability for each matching rule
   and supplies a structured prediction when a result must be derived. The
   recorded outcome stays on the verifier side. Fixed effects come directly
   from the policy.
4. Python compares the predictions with the recorded effects and assigns one
   verdict per action. Public-action records compare the observed state,
   observation and feedback channels. Legacy `effect_event_v2` buckets compare
   normalized effects. Uncovered records are counted as unknown.
5. Reflect on the replay report with the full set of L1 cards available in every
   round. Recheck each revised candidate. Select the
   candidate with the most supported records, then the fewest conflicts, then
   the earliest round. Render the selected policy to `SKILL.md`.

This validation uses public training histories. A separate held-out evaluator
measures how a solver uses the resulting skill.

## Run

From the repository root, install the package in the environment that contains
the benchmark dependencies. Synthesis uses a local vLLM endpoint serving
`Qwen3-8B` with a 32,768-token context.

```sh
python -m pip install -e .
python -m algorithm.skillstate.python_replay.prepare_suite runs/python-replay-inputs
python -m algorithm.skillstate.python_replay.synthesize_skills GB01 \
  --family multi_select --gpu 3 --port 19213 \
  --buckets runs/python-replay-inputs/multi_select/GB-buckets.json \
  --output runs/python-replay-gb01
```

Use `--l1-root` to reuse a directory containing `<instance>/skills.json` for
the exact input buckets. Use a fresh output directory after changing bucket
format or replay code. Per-round candidates and reports are stored under
`L2/<family>/<instance>/round-*/` for public action buckets. Legacy runs omit the
family path component.

The early P/W/MX/GB batches used the legacy implementation at
[`d36d3116`](https://github.com/alex-jojo/3/commit/d36d3116725775036d6f4277f962a2beb2f87723)
or its standalone equivalent. Use that revision and the original frozen bucket
inputs and prompts to reproduce those historical runs exactly.

## Event-conditioned L2 library

Use the event-library entry point to generate or reuse L1 bucket cards and
refine one L2 policy per event family. Each proposal receives the group's L1
cards and training records. During replay the model checks the pre-action
conditions of event-matched rules together for each record. Python applies
explicit priorities and scores the effective predictions against observed
effects. Reflection uses that record-level verdict and action-local evidence.

```sh
python -m algorithm.skillstate.python_replay.synthesize_event_l2 GB01 \
  --family multi_select --gpu 3 --port 19213 --workers 16 \
  --buckets runs/python-replay-inputs/multi_select/GB-buckets.json \
  --output runs/python-event-l2-gb01
```

Pass `--l1-root PATH` to reuse `PATH/GB01/skills.json`. Each family exports
one complete model candidate, ranked by record support, then fewest conflicts,
then earliest round. Under `L2/<family>/<instance>/`, `L1_LIBRARY.md` contains
the original cards and `SKILL_LIBRARY.md` concatenates the selected L2 policies.
The manifest identifies the source candidate and the `event_conditioned_python_v1`
protocol. Use a separate output directory for each replay protocol. Group cost
reports count event-matched rule assessments in `logical_pairs`. A single
verification request can assess several rules. The hierarchy currently ends
at the L2 library.

## Regression tests

```sh
python -m unittest discover -s algorithm/skillstate/python_replay -t .
```
