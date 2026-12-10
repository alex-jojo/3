"""Exercise family boundaries, complete model provenance and replay without a GPU."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from ..python_replay.bucket_skills import build_tasks
from ..python_replay.effect_buckets import group as make_buckets
from .event_family import Group, event_family, group_evidence, partition
from .group_refinement import pair_regressions
from .synthesize_event_l2 import read, run_instance, usage, CountedFactory
from .test_replay import Model, answer, rule


class FamilyTests(unittest.TestCase):
    def test_keys_and_paths(self):
        for key in ('tool', 'name', 'action', 'op'):
            self.assertEqual(event_family({key: 'pack', 'arg': 1}), f'{key}:pack')
            self.assertEqual(event_family({key: 'pack', 'arg': 2}), f'{key}:pack')
        self.assertEqual(event_family({'submitted': 'B'}), 'submitted:*')
        self.assertEqual(event_family({'action': {'tool': 'press', 'arg': 1}}), 'action.tool:press')
        self.assertNotEqual(event_family({'name': 'pack'}), event_family({'tool': 'pack'}))
        a, b = {'v': 2, 'w': 1}, {'w': 1, 'v': 2}
        self.assertEqual(event_family(a), event_family(b))
        self.assertTrue(event_family({'op': {'arg': 1}}).startswith('exact:'))
        self.assertNotEqual(event_family(a), event_family({'w': 0, 'v': 2}))
        self.assertRegex(Group('tool:../A:B').directory, r'^[a-z0-9-]+$')

    def test_semantic_records_keep_concrete_actions(self):
        event = {'tool': 'pack'}
        cards = [dict(bucket_id='B', event=event, n=2, skill='Observed packing', effect={})]
        rows = [dict(record_id=str(i), bucket_id='B', condition={'x': i}, task_event=event,
                     source={'event': {'name': 'click', 'arg': i}}) for i in range(2)]
        g, = partition(cards, rows)
        self.assertEqual(g.key, 'tool:pack')
        evidence = group_evidence(g)
        self.assertEqual(evidence['buckets'][0]['concrete_event_counts'], [['S1', 'E1', 1], ['S2', 'E2', 1]])
        self.assertEqual(list(evidence['concrete_events'].values()), [r['source']['event'] for r in rows])
        for bad_cards, bad_rows in [(cards * 2, rows), (cards, rows[:1]), (cards, rows * 2),
                                     (cards, [{**rows[0], 'task_event': {'tool': 'seal'}}, rows[1]])]:
            with self.assertRaises(ValueError):
                partition(bad_cards, bad_rows)

    def test_pair_regressions_ignore_competing_rules(self):
        def candidate(labels):
            return {'policy': {'rules': [{'id': key} for key in labels]}, 'report': {'records': [
                {'record_id': '1', 'assessments': [answer(k, v) for k, v in labels.items()]}]}}
        before = candidate({'R1': 'support', 'R2': 'unknown'})
        self.assertEqual(pair_regressions(before, candidate({'R1': 'support', 'R2': 'conflict'})), [])
        for new, loss in [({'R2': 'support'}, 'removed'), ({'R1': 'unknown', 'R2': 'support'}, 'unknown')]:
            self.assertEqual(pair_regressions(before, candidate(new))[0]['lost_records'], {'1': loss})

    def test_transport_cost_includes_retries_and_missing_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in (1, 2):
                call = Path(tmp, 'round-0', 'replay', 'pair', f'attempt-{i}', 'calls', '000001')
                call.mkdir(parents=True)
                (call / 'CALL_STATE.json').write_text(json.dumps({'metadata': {'phase': 'verification'}}))
                if i == 2:
                    (call / 'raw_response.json').write_text(json.dumps({'usage': {'prompt_tokens': 7, 'completion_tokens': 3}}))
            cost = usage(Path(tmp), CountedFactory(None))
            self.assertEqual((cost['requests_by_phase']['verification'], cost['retries'], cost['input_tokens'],
                              cost['output_tokens'], cost['missing_usage']), (2, 1, 7, 3, 1))

    def test_train_to_library_resume_and_invalid_scope(self):
        source = {'instance': 'GB01', 'case': 'H1', 'condition': {'gift_wrap': True}, 'refs': {},
                  'terminal_result': {'later_secret': 911}, 'missing_outcome_fields': []}
        data = make_buckets([{**source, 'action_id': str(i), 'event': {'tool': tool}, 'outcome': {'reward': score}}
                             for i, (tool, score) in enumerate([('pack', 1), ('pack', 0), ('seal', 1)])])
        cards = [{'bucket': b, 'skill': 'Observed ' + b['id'], 'condition_ids': []} for b in build_tasks(data, 'GB01')]
        calls, produced = Counter(), {}
        def reply(payload, meta):
            phase = meta['phase']
            calls[phase] += 1
            if phase == 'verification':
                event = payload['rule']['event']
                self.assertEqual(event, payload['record']['event'])
                # A deliberately contradictory judge label must survive aggregation.
                label = 'conflict' if payload['rule']['rule_id'] == 'R1' and event['tool'] == 'pack' else 'support'
                return {**answer(payload['rule']['rule_id'], label), 'applies': 'yes'}
            group = payload['event_family']
            tool = group.split(':')[1]
            local = payload.get('buckets', payload.get('l1_cards'))
            self.assertEqual({c['bucket_id'] for c in local}, {c['bucket']['id'] for c in cards if c['bucket']['event']['tool'] == tool})
            if phase == 'reflection':
                self.assertNotIn('trajectories', payload)
                self.assertNotIn('later_secret', json.dumps(payload))
                self.assertEqual(len(payload['failures']), 2)
            r = {**rule('R1' if phase == 'propose' else 'R2', tool), 'supporting_buckets': [local[0]['bucket_id']]}
            value = {'rules': [r], 'unresolved': ['Model-authored uncertainty.']}
            produced[group] = value
            if calls['propose'] == 1 and phase == 'propose':
                return {**value, 'rules': [{**r, 'event': {'tool': 'unrelated'}}]}
            return value

        inputs = SimpleNamespace(family='multi_select', training=lambda _: [{'id': 'H1'}], training_id=lambda r: r['id'],
                                 pyramid_context='Public packing instructions')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(buckets=root / 'b.json', output=root / 'out', l1_root=root / 'l1', workers=2, max_reflections=1)
            args.buckets.write_text(json.dumps(data))
            (args.l1_root / 'GB01').mkdir(parents=True)
            (args.l1_root / 'GB01' / 'skills.json').write_text(json.dumps(cards))
            run_instance(inputs, 'GB01', args, lambda _: Model(reply))
            self.assertEqual(calls, {'propose': 3, 'reflection': 1, 'verification': 5})
            folder = args.output / 'L2' / 'multi_select' / 'GB01'
            manifest = read(folder / 'manifest.json')
            library = folder / 'SKILL_LIBRARY.md'
            text = library.read_text(encoding='utf-8')
            self.assertEqual(len(manifest['groups']), 2)
            for entry in manifest['selections']:
                g = folder / entry['directory']
                selected = read(g / 'selected-policy.json')
                self.assertEqual(selected, produced[entry['event_family']])
                self.assertEqual(selected, read(g / entry['policy_source'])['value'])
                self.assertEqual(text.count((g / 'SKILL.md').read_text(encoding='utf-8')), 1)
                report = read(g / 'selected-verification.json')
                for c in report['rule_counts'].values():
                    self.assertEqual(sum(c.values()), len(report['records']))
            run_instance(inputs, 'GB01', args, lambda _: Model(self.fail))
            self.assertEqual(library.read_text(encoding='utf-8'), text)
            hits = sum(sum(read(folder / e['directory'] / 'cost.json')['cache_hits_this_invocation'].values()) for e in manifest['groups'])
            self.assertEqual(hits, 8)
            args.max_reflections = 0
            with self.assertRaisesRegex(ValueError, 'fresh output'):
                run_instance(inputs, 'GB01', args, lambda _: Model(self.fail))
            inputs.training = lambda _: [{'id': 'OTHER'}]
            with self.assertRaisesRegex(ValueError, 'only training cases'):
                run_instance(inputs, 'GB01', args, lambda _: Model(self.fail))
