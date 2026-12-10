"""Plan v8 event-conditioned generation for the complete benchmark catalog."""
import argparse
from collections import Counter
from pathlib import Path

from ..event_library import read
from ..python_replay.bucket_skills import build_tasks, dump, l1_reuse_plan
from ..python_replay.effect_buckets import action_section, for_family
from ..python_replay.l2_refinement import prepare
from ..python_replay.python_triples import catalog
from .action_rules import PROTOCOL
from .event_family import partition_actions
from .group_refinement import VERSION


def training_plan(data, instance, training_ids, l1_file):
    section = action_section(data, instance)
    tasks = build_tasks(data, instance)
    seen = {r['case'] for task in tasks for r in task['evidence']}
    seen.update(r['case'] for name in ('completion_steps', 'protocol_steps') for r in section.get(name, []))
    if seen != training_ids or len(training_ids) != 20:
        raise ValueError(f'{instance}: bucket coverage differs from the twenty public training cases')

    # These placeholders are used only to project the records for planning.
    preview = [dict(bucket=task, skill='Planning only') for task in tasks]
    cards, evidence, records = prepare(preview, data, instance)
    groups = [] if evidence.get('case_outcomes') and not cards else partition_actions(cards, records)
    reuse = False
    if l1_file.is_file():
        try:
            reuse_plan = l1_reuse_plan(read(l1_file), data, instance)
        except ValueError:
            pass  # Generate fresh L1 for incompatible archived buckets.
        else:
            # load_l1 regenerates cards whose learnable membership changed.
            reuse = all(row is None or row['skill'].strip() for _, row in reuse_plan)
    return dict(training_cases=len(seen), records=len(records), cards=len(cards), groups=len(groups),
                reuse_l1=reuse)


def build_plan(root):
    from evaluation.baseline_suites import Suite
    from skill_experiments.family_inputs import FamilyInputs

    expected = catalog()
    plans = {}
    for path in sorted((root / 'inputs').glob('*/*-buckets.json')):
        family = path.parent.name
        data = for_family(read(path), family)
        for instance in data['instances']:
            key = family, instance
            if key not in expected or key in plans:
                raise ValueError(f'Unexpected or duplicate instance: {family}/{instance}')
            inputs = FamilyInputs(family, instance)
            if not inputs.pyramid_context.strip():
                raise ValueError(f'Missing public task context for {family}/{instance}')
            training_ids = {inputs.training_id(row) for row in inputs.training(instance)}
            training = training_plan(data, instance, training_ids, root / 'l1' / family / instance / 'skills.json')
            suite = Suite(family, instance)
            if len(suite.questions) != 12 or (family == 'multi_select' and suite.protocol != 'interactive'):
                raise ValueError(f'Unexpected held-out plan for {family}/{instance}')
            plans[key] = dict(family=family, instance=instance, buckets=path.relative_to(root).as_posix(),
                              algorithm=VERSION, verification_protocol=PROTOCOL, **training,
                              protocol=suite.protocol, heldout_cases=len(suite.questions),
                              case_workers=12, external_run=None)
    if expected != plans.keys():
        missing = ', '.join(f'{f}/{i}' for f, i in sorted(expected - plans.keys()))
        raise ValueError(f'Missing public bucket inputs for: {missing}')
    return sorted(plans.values(), key=lambda p: (int(p['instance'][-2:]), p['family'], p['instance']))


def write_plan(root):
    plan = build_plan(root)
    target = root / 'plan.json'
    if target.exists() and read(target) != plan and (root / 'jobs').exists():
        raise ValueError('Existing job receipts belong to a different plan. Use a fresh run directory.')
    dump(target, plan)
    print(f'{len(plan)} instances, {sum(p["groups"] for p in plan)} action groups, '
          f'{sum(p["heldout_cases"] for p in plan)} held-out cases', dict(Counter(p['family'] for p in plan)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Run directory containing inputs/<family>/*-buckets.json')
    write_plan(parser.parse_args().run_dir)
