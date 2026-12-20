import tempfile
import unittest
from pathlib import Path
from dataset import answer, generate, load_split
from metrics import grade, summarize

class Tests(unittest.TestCase):
    def test_tie_and_block(self):
        state={'energy': 3, 'tasks':[{'id':'z','priority':4,'cost':2,'blocked':False},{'id':'a','priority':4,'cost':2,'blocked':False},{'id':'b','priority':5,'cost':1,'blocked':True}]}
        self.assertEqual(answer(state), {'action':'EXECUTE','task':'a'})
        state['energy']=0
        self.assertEqual(answer(state), {'action':'WAIT','task':None})
    def test_reproducible_and_disjoint(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self.assertEqual(generate(a), generate(b))
            splits=[load_split(a,s) for s in ('train','validation','test')]
            ids=[r['id'] for split in splits for r in split]
            task_ids=[t['id'] for split in splits for r in split for t in r['state']['tasks']]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(task_ids), len(set(task_ids)))
            for split in splits:
                self.assertTrue(all(answer(r['state'])==r['target'] for r in split))
            with open(Path(a)/'train.jsonl','a') as f: f.write('tamper')
            with self.assertRaises(ValueError): load_split(a,'train')
    def test_strict_metrics(self):
        t={'action':'WAIT','task':None}
        self.assertTrue(grade('{"action":"WAIT","task":null}',t)['correct'])
        self.assertFalse(grade('Here: {"action":"WAIT","task":null}',t)['json_valid'])
        self.assertFalse(grade('{"action":"WAIT","task":2}',t)['schema_valid'])
        self.assertEqual(summarize([grade('{}',t),grade('{"action":"WAIT","task":null}',t)])['correct'],0.5)
