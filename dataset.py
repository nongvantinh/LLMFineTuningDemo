"""Deterministic synthetic resource-constrained task-selection dataset."""
import argparse
import hashlib
import json
import random
from pathlib import Path

RULES = ("Select the feasible task with greatest priority. A task is feasible when it is not blocked "
         "and its energy cost does not exceed available energy. Break priority ties by lower energy "
         "cost, then lexicographically smaller task ID. If no task is feasible, choose WAIT. "
         'Return only JSON with keys action and task. Use {"action":"EXECUTE","task":"<id>"} '
         'or {"action":"WAIT","task":null}.')

def answer(state):
    feasible = [t for t in state['tasks'] if not t['blocked'] and t['cost'] <= state['energy']]
    if not feasible:
        return {'action': 'WAIT', 'task': None}
    task = min(feasible, key=lambda t: (-t['priority'], t['cost'], t['id']))
    return {'action': 'EXECUTE', 'task': task['id']}

def build_split(split, count, seed):
    rng = random.Random(seed)
    out = []
    for i in range(count):
        energy = rng.randint(0, 12)
        tasks = [{'id': f'{rng.getrandbits(48):012x}', 'priority': rng.randint(1, 5),
                  'cost': rng.randint(1, 12), 'blocked': rng.random() < 0.25}
                 for j in range(rng.randint(2, 5))]
        rng.shuffle(tasks)
        state = {'energy': energy, 'tasks': tasks}
        prompt = RULES + '\nState: ' + json.dumps(state, separators=(',', ':'))
        out.append({'id': f'{split}-{i:04d}', 'prompt': prompt, 'target': answer(state), 'state': state})
    return out

def generate(root, seed=42, train=600, validation=100, test=100):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {'seed': seed, 'type': 'synthetic rule-based task selection', 'splits': {}}
    for j, (split, count) in enumerate((('train', train), ('validation', validation), ('test', test))):
        rows = build_split(split, count, seed + 1009 * j)
        path = root / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows), encoding='utf-8')
        manifest['splits'][split] = {'count': count, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest

def load_split(root, split):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    path = root / f'{split}.jsonl'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['splits'][split]['sha256']:
        raise ValueError('Dataset hash mismatch: ' + split)
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if len(rows) != manifest['splits'][split]['count']:
        raise ValueError('Dataset count mismatch: ' + split)
    return rows

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data')
    args = parser.parse_args()
    print(json.dumps(generate(args.output), indent=2))
