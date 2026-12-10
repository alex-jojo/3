"""Package event-conditioned policies using the requested replay protocol."""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from .python_replay import l2_refinement as baseline
from .python_replay.bucket_skills import dump
from .python_replay.effect_buckets import action_section, for_family
from .llm_replay.event_family import digest, group_evidence, partition
from .llm_replay.group_refinement import CountedFactory
from .python_replay.synthesize_skills import load_l1


def read(path):
    return json.loads(path.read_bytes())


def usage(folder, counted):
    """Cumulative actual transport attempts and reported tokens, including invalid responses."""
    phases = dict.fromkeys(('propose', 'verification', 'reflection'), 0)
    totals = Counter(input_tokens=0, output_tokens=0, missing_usage=0, retries=0)
    requests_per_pair = Counter()
    for path in folder.glob('round-*/**/calls/*/CALL_STATE.json'):
        state = read(path)
        phase = state['metadata']['phase']
        phases[phase] += 1
        requests_per_pair[path.parents[3]] += 1
        raw = path.with_name('raw_response.json')
        try:
            tokens = read(raw)['usage']
            totals['input_tokens'] += tokens['prompt_tokens']
            totals['output_tokens'] += tokens['completion_tokens']
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            totals['missing_usage'] += 1
    totals['retries'] = sum(n - 1 for n in requests_per_pair.values())
    return dict(**totals, requests_by_phase=phases, cache_hits_this_invocation=dict(counted.cache_hits))


def run_library(inputs, instance, args, factory, version, refiner, *, partitioner=partition, parallel_actions=False):
    """Build the same event library with the selected record verification protocol."""
    data = for_family(read(args.buckets), inputs.family)
    allowed = {inputs.training_id(row) for row in inputs.training(instance)}
    section = action_section(data, instance)
    cases = {row['case'] for parent in section['buckets']
             for leaf in parent['event_buckets'] for row in leaf['members']}
    cases.update(row['case'] for row in section.get('completion_steps', []))
    cases.update(row['case'] for row in section.get('protocol_steps', []))
    if not cases or not cases <= allowed:
        raise ValueError(f'Input buckets must contain only training cases: unexpected {sorted(cases - allowed)}')
    folder = args.output / 'L2' / inputs.family / instance
    manifest = folder / 'manifest.json'
    if folder.exists() and any(folder.iterdir()) and not manifest.exists():
        raise ValueError('Use a separate output directory for event-conditioned L2')
    rows = load_l1(inputs, instance, args, factory, inputs.family, data)
    cards, evidence, records = baseline.prepare(rows, data, instance)
    outcomes = evidence.get('case_outcomes', [])
    groups = [] if outcomes and not cards else partitioner(cards, records)
    index = [dict(event_family=g.key, directory=g.directory, bucket_ids=[c['bucket_id'] for c in g.cards],
                  record_ids=[r['record_id'] for r in g.records]) for g in groups]
    signature = digest([version, inputs.family, instance, data.get('schema'), cards, records, inputs.pyramid_context,
                        args.max_reflections, sorted(allowed), index] + ([outcomes] if outcomes else []))
    if manifest.exists() and read(manifest)['input_sha256'] != signature:
        raise ValueError('Changed library inputs require a fresh output directory')
    folder.mkdir(parents=True, exist_ok=True)
    header = dict(algorithm=version, family=inputs.family, instance=instance, input_sha256=signature,
                  training_cases=sorted(cases), groups=index)
    dump(manifest, {**header, 'status': 'running'})
    parts = ['# L2 Skill Library\n']
    # A plain L1 library uses precisely the same model-authored cards as the L2 run.
    l1 = ['# L1 Skill Library\n', *(f"## {c['bucket_id']}\n\n{c['skill']}\n" for c in cards)]

    def build(group, request_pool=None):
        current = folder / group.directory
        counted = CountedFactory(factory, request_pool)
        proposal = group_evidence(group)
        related = outcomes
        if section.get('protocol_steps'):
            group_cases = {record['source']['case'] for record in group.records}
            related = [outcome for outcome in outcomes if outcome['case'] in group_cases]
        if related:
            proposal['case_outcomes'] = related
        best = refiner(inputs, instance, group.cards, proposal, group.records, data.get('schema'),
                       current, counted, args.workers, args.max_reflections, family=group.key)
        report = read(current / 'selection.json')
        cost = usage(current, counted)
        cost['logical_pairs'] = sum(len(row['assessments']) for p in current.glob('round-*/verification.json')
                                    for row in read(p)['records'])
        cost['deferred_records_by_round'] = {p.parent.name: len(read(p)['deferred_record_ids'])
                                             for p in current.glob('round-*/reflection-input.json')}
        dump(current / 'cost.json', cost)
        policy_source = f"round-{best['round']}/candidate/result.json"
        if read(current / policy_source)['value'] != best['policy']:
            raise ValueError('Selected policy differs from the complete model candidate')
        entry = dict(event_family=group.key, directory=group.directory, selected_round=report['selected_round'],
                     policy_source=policy_source, rules=len(best['policy']['rules']), **best['report']['counts'])
        if 'operational_policy' in best:
            entry.update(operational_policy_source='operational-policy.json',
                         operational_rules=len(best['operational_policy']['rules']))
        return entry

    if parallel_actions and args.workers > 1 and len(groups) > 1:
        # Action coordinators may wait for replay. Only the shared request pool invokes the model.
        with ThreadPoolExecutor(args.workers) as requests, ThreadPoolExecutor(min(args.workers, len(groups))) as actions:
            selected = list(actions.map(partial(build, request_pool=requests), groups))
    else:
        selected = [build(group) for group in groups]
    parts.extend((folder / entry['directory'] / 'SKILL.md').read_text(encoding='utf-8') for entry in selected)
    for name, text in [('L1_LIBRARY.md', l1), ('SKILL_LIBRARY.md', parts)]:
        target = folder / name
        tmp = target.with_suffix('.tmp')
        tmp.write_text('\n'.join(text), encoding='utf-8')
        tmp.replace(target)
    dump(manifest, {**header, 'status': 'completed', 'selections': selected})
