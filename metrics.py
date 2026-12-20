"""Strict JSON/schema/decision evaluation; no model-specific repair."""
import json

def grade(raw, target):
    try:
        obj = json.loads(raw.strip())
    except (ValueError, TypeError):
        return {'json_valid': False, 'schema_valid': False, 'correct': False}
    valid = (isinstance(obj, dict) and set(obj) == {'action', 'task'} and
             ((obj['action'] == 'WAIT' and obj['task'] is None) or
              (obj['action'] == 'EXECUTE' and isinstance(obj['task'], str))))
    return {'json_valid': True, 'schema_valid': valid, 'correct': valid and obj == target}

def summarize(rows):
    if not rows:
        raise ValueError('No evaluation examples')
    return {'n': len(rows), **{k: sum(r[k] for r in rows) / len(rows)
                               for k in ('json_valid', 'schema_valid', 'correct')}}
