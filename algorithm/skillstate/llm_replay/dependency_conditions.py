"""Keep training-example identities out of Dependency action-rule conditions."""
import re


INSTRUCTION = """
Use pre-action task facts such as required_output, available_outputs, prerequisites
and remaining resources in each when. Keep case, sample, record, bucket, state
and opening identifiers in evidence only. Never select a branch by a particular
work order, a list of orders, or any part of an order identifier. For a genuine
call-target check, write arguments.work_order_id == opening.initial.work_order_id
or its != form. Other task identifiers may express a real component, output or
prerequisite. Use the current order binding for action arguments copied from the
opening. Leave distinctions without a task-fact basis unresolved."""

_METADATA = re.compile(
    r'\b(?:work[ _-]?order[ _-]?(?:ids?|number)|'
    r'(?:case|sample|training|trajectory|record|bucket|state|opening|instance|task)[ _-]?(?:ids?|number|index)|'
    r'training[-_]R?\d+|R\d{2,}|source[./]case)\b|'
    r'\b(?:case|sample|trajectory|record|bucket|work[ _-]order)\b'
    r'(?=\s*(?:[=!<>]|\b(?:in|is|matches|begins|starts|ends|prefix|suffix)\b))', re.I)
_ORDER_RELATION = re.compile(
    r'(?<![\w.])(?:arguments\.)?work_order_id\s*(?:==|!=|matches|does not match)\s*'
    r'opening\.initial\.work_order_id(?=\s*(?:$|[)]|\band\b|\bor\b|&&|\|\|))', re.I)

# A training case and a real component can share a spelling. Accept that value
# in a direct test of the task field only if the records independently ground it.
_TASK_VALUE = re.compile(
    r"""\b(?P<field>[a-zA-Z_]\w*)\s*(?:==|!=|\bcontains\b)\s*(?P<q>['"])(?P<value>[^'"]+)(?P=q)"""
    r"""|(?P<q2>['"])(?P<member>[^'"]+)(?P=q2)\s+(?:not\s+)?in\s+(?:[\w.]+\.)?(?P<collection>\w+)\b""")


def condition_check(records, evidence):
    identities = set(evidence.get('openings', ())) | set(evidence.get('pre_action_states', ()))
    identities.update(evidence.get('concrete_events', ()))
    identities.update(row['case'] for row in evidence.get('case_outcomes', ()))
    task_values = set()

    def collect(facts):
        for key, value in facts.items():
            field = key.rsplit('.', 1)[-1]
            if _METADATA.search(field) or field in {'id', 'case', 'sample', 'record', 'trajectory'}:
                if isinstance(value, str):
                    identities.add(value)
            elif isinstance(value, dict):
                collect(value)
            elif isinstance(value, str):
                task_values.add((field, value))
            elif isinstance(value, list):
                task_values.update((field, item) for item in value if isinstance(item, str))

    for row in records:
        identities.update((row['record_id'], row['bucket_id'], row['source']['case']))
        collect(row['condition'])
    literals = '|'.join(re.escape(s) for s in sorted(identities, key=len, reverse=True) if s)
    identifier = re.compile(r'(?<!\w)(?:' + literals + r')(?!\w)', re.I) if literals else None

    def checked_task_value(match):
        field = match['field'] or match['collection']
        value = match['value'] or match['member']
        if (field, value) in task_values:
            return field
        return match[0]

    def check(condition):
        remaining = _ORDER_RELATION.sub(' ', condition)
        remaining = _TASK_VALUE.sub(checked_task_value, remaining)
        if _METADATA.search(remaining) or (identifier and identifier.search(remaining)):
            raise ValueError("Dependency branch 'when' uses an example identifier. Use pre-action "
                             "task facts, or leave the distinction unresolved." + INSTRUCTION)

    return check
