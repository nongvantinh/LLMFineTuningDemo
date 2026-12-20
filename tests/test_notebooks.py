import ast
import json
import unittest
from make_notebook import build, FILES, MODELS, ROOT

class NotebookTests(unittest.TestCase):
    def test_all_models(self):
        for key in MODELS:
            with self.subTest(model=key):
                nb=build(key)
                self.assertEqual(nb, json.loads((ROOT/'notebooks'/f'{key}.ipynb').read_text()))
                codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
                for code in codes:
                    compile(code,'<cell>','exec')
                self.assertIn(f'MODEL = {key!r}',codes[0])
                tree=ast.parse(codes[1])
                embedded=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='files')
                self.assertEqual(embedded,{f:(ROOT/f).read_text() for f in FILES})
    def test_generic_notebook(self):
        self.assertEqual(build(),json.loads((ROOT/'fine_tuning_demo.ipynb').read_text()))
