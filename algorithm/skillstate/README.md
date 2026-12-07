# SkillState effect and event pipeline

SkillState projects one condition–event–outcome row per recorded action, groups the rows by observed effect and then by event, and writes one L1 evidence card per group. L2 synthesizes an operational skill, checks it against the training records, and uses the replay results to refine and select a draft.

- [python_triples.py](python_triples.py) projects the public trajectory with references to its source fields.
- [effect_buckets.py](effect_buckets.py) groups projected records by effect and event.
- [prepare_suite.py](prepare_suite.py) generates and audits inputs for instances 01–12 in each of MX, GB, P, and W.
- [bucket_skills.py](bucket_skills.py) and [l1_support.py](l1_support.py) build and validate L1 evidence cards.
- [l2_refinement.py](l2_refinement.py) defines the L2 prompts, replay checks, retries, and candidate selection.
- [synthesize_skills.py](synthesize_skills.py) runs the L1 and L2 stages.

## Run the pipeline

Install the benchmark from the repository root. To synthesize a skill, supply a vLLM server serving Qwen3-8B with a 32,768-token context on the indicated GPU.

```sh
python -m pip install -e .
python -m algorithm.skillstate.prepare_suite runs/effect-suite-inputs
python -m algorithm.skillstate.synthesize_skills P01 --gpu 3 --port 19213 \
  --buckets runs/effect-suite-inputs/P-buckets.json --output runs/bucket-synthesis
```

To group an existing projection file, use `python -m algorithm.skillstate.effect_buckets projected-triples.jsonl effect-buckets.json`. To reuse the L1 cards from the same bucket inputs, pass `--l1-root` with the directory containing `<instance>/skills.json`.

The output stores model calls, candidate policies, replay verdicts, and the selected `SKILL.md` under `L2/<instance>/`. Use a fresh output directory when changing inputs or prompts.

```sh
python -m unittest algorithm.skillstate.test_l2_refinement
```
