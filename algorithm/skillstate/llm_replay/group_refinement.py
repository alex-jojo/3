"""Event-local candidate provenance, regression evidence and run accounting."""
from collections import Counter
from copy import deepcopy
from threading import Lock

from jsonschema import Draft7Validator

from ..python_replay import l2_refinement as baseline
from .event_family import digest, event_family
from .replay import historical_evidence

VERSION = 'event_conditioned_llm_v3_overrides'
SCOPE = """Write a complete policy for the indicated event family. Use the concrete arguments
and all supplied L1 cards. Contrast outcomes for the same action, naming the particular
observed channel that supports or contradicts a claim. Different effects can support the
same prediction. Distinguish applicability from outcome. Only facts available before
this action may be conditions. Preserve uncertainty in unresolved. Do not infer a sequence
of operations. Each concrete_event_counts entry gives a state ID, concrete event ID and
multiplicity for a normalized action. Return the complete policy including unresolved items."""


def signature(base, family, proposal, reflection, schema, factory, folder):
    settings = vars(factory(folder / 'count').settings)
    return digest([VERSION, base, family, proposal, baseline.STATE_EVIDENCE, reflection, schema, settings])


def candidate_validator(family, cards, schema):
    validator = Draft7Validator(schema)

    def validate(value):
        error = next(validator.iter_errors(value), None)
        if error:
            raise ValueError(f'Invalid family policy at {list(error.path)}: {error.message}')
        if any(event_family(r['event']) != family for r in value['rules']):
            raise ValueError('Rule action is outside this event family')
        # The shared validator normalizes citations in place. Never publish that copy.
        baseline.validate_policy(deepcopy(value), cards)
        return value

    return validate


def pair_regressions(previous, current):
    old = {r['id']: r for r in previous['policy']['rules']}
    new = {r['id']: r for r in current['policy']['rules']}
    lost = {}
    for before, after in zip(previous['report']['records'], current['report']['records'], strict=True):
        if before['record_id'] != after['record_id']:
            raise ValueError('Mismatched record IDs in successive rounds')
        verdicts = {a['rule_id']: a['verdict'] for a in after['assessments']}
        for a in before['assessments']:
            rid = a['rule_id']
            label = verdicts.get(rid, 'removed')
            if a['verdict'] == 'support' and label != 'support':
                lost.setdefault(rid, {})[before['record_id']] = label
    return [dict(rule_id=rid, previous_rule=old[rid], current_rule=new.get(rid), lost_records=rows)
            for rid, rows in lost.items()]


def reflection_evidence(context, policy, report, cards, model, summary, regressions, instruction, family, outcomes=()):
    lost = {rid for entry in regressions for rid in entry['lost_records']}
    failures = [r for r in report['records'] if r['verdict'] != 'support' or r['record_id'] in lost]
    failures.sort(key=lambda r: (r['record_id'] not in lost, r['verdict'] != 'conflict'))
    payload = dict(event_family=family, candidate=policy, l1_cards=cards, rule_counts=report['rule_counts'],
                   verification_counts=report['counts'], verification_by_event=summary, support_regressions=regressions,
                   failures=[], deferred_record_ids=[r['record_id'] for r in failures])
    if outcomes:
        payload['case_outcomes'] = outcomes
    for row in failures:
        detail = {k: row[k] for k in ('record_id', 'bucket_id', 'assessments', 'verdict')}
        trial = {**payload, 'failures': [*payload['failures'], {**detail, **historical_evidence(row)}],
                 'deferred_record_ids': [k for k in payload['deferred_record_ids'] if k != row['record_id']]}
        if model.counter(baseline.messages(context, instruction, trial)) + 4096 <= model.settings.context_window:
            payload = trial
    if failures and not payload['failures']:
        raise ValueError('A complete action-local reflection example exceeds the context window')
    return payload


class CountedFactory:
    """Count cache hits per invocation. RecordedModel logs provide durable API usage."""
    def __init__(self, factory):
        self.factory = factory
        self.cache_hits = Counter()
        self.lock = Lock()

    def __call__(self, folder):
        return self.factory(folder)

    def cache_hit(self, phase):
        with self.lock:
            self.cache_hits[phase] += 1
