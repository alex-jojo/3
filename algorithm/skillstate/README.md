# SkillState effect and event pipeline

The input is the public training trajectory rendered by the benchmark's `FamilyInputs`. Projection, state comparison, grouping and the coverage audit use Python. L1 uses an author model to select supported conditions. L2 proposes rules and judges applicability, then Python compares predictions with the observed channels.

## Prepare public training evidence

Run from the algorithm checkout, with [alex-jojo/bench](https://github.com/alex-jojo/bench) installed in the same Python environment. The benchmark catalog contains 16 environments with 12 instances each. Keep the family in every instance identifier, since the ledger and railway both use R01 through R12.

```sh
python -m pip install -e /path/to/bench
python -m algorithm.skillstate.prepare_suite runs/effects
python -m algorithm.skillstate.python_triples --family dependency --instance R01 --out ledger.jsonl
python -m algorithm.skillstate.effect_buckets ledger.jsonl ledger-buckets.json
```

Each public action produces one `public_action_v3` row. Automatic end checks are attached to the last action. Source pointers reference keys in the indexed public trajectory. [public_steps.py](public_steps.py) maps public inputs, immediate receipts and terminal results into the following channels.

- `state_diff` describes comparisons between recorded state values. JSON Pointer paths use zero-based array indices. The six operations are `changed`, `added`, `removed`, `unchanged`, `missing_before` and `missing_after`. Complete snapshots establish key absence. An omitted field in a partial receipt has unknown value. Explicit JSON null is a value.
- `observations` stores returned information, including inventory reads. A read can occur alongside a separately observed state transition.
- `feedback` stores immediate and terminal outcomes with their timing. A final reward is attached once. A classification submission can have feedback alone.

The [diff engine](state_diff.py) compares objects recursively, preserves the order and multiplicity of sequences, and supports declared sets and bit sequences. Use the public input mappings to describe new receipt layouts and collection types. Unknown receipt values remain observations. Unrecognized envelope paths appear in the audit. The raw pre-action and after-state values stay with each member. The bucket key uses the observed changes, missing scopes, observations and feedback, followed by the exact event. Equal state fields do not split buckets by their values.

`runs/effects/input-summary.json` reports training cases, actions, buckets, missing state fields, unmapped paths and separately verifiable state, observation and feedback counts per family/instance. These counts measure public evidence availability. Model performance requires a separate evaluation.

## Synthesize a skill

Supply a local vLLM server serving Qwen3-8B with a 32,768-token context.

```sh
python -m algorithm.skillstate.synthesize_skills P01 --gpu 3 --port 19213 \
  --buckets runs/effects/state_prediction/P-buckets.json --output runs/synthesis
```

L1 and L2 outputs use `L1/<family>/<instance>/` and `L2/<family>/<instance>/` for v3. To reuse L1 cards, pass the directory containing `<instance>/skills.json` via `--l1-root`. Use a fresh output directory for new inputs. Archived v1 and v2 bucket files retain their original interpretation.

L2 replay reports a verdict per observed channel and one verdict per action. A channel without testable evidence remains unknown. Missing state scopes are excluded from state comparisons. A contradiction on an observed channel is a conflict. Action support requires agreement on all testable channels. Replay uses the pre-action condition and event, hiding the submitted label for label decisions.

```sh
python -m unittest discover -s algorithm/skillstate -t .
```
