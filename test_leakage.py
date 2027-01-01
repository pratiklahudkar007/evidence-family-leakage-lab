import unittest,json,csv,io,math
from fastapi.testclient import TestClient
from leakage import *
from app import app

class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.docs=generate(700);cls.stable=suite(700,'stable')
    def test_size(self):self.assertEqual(len(self.docs),2400)
    def test_unique_key(self):self.assertEqual(len({d.key for d in self.docs}),2400)
    def test_families(self):self.assertEqual(len({d.family for d in self.docs}),240)
    def test_balanced(self):self.assertEqual(sum(d.label for d in self.docs),1200)
    def test_reproducible_data(self):self.assertEqual(self.docs,generate(700))
    def test_split_partition(self):
        for m in MODES:
            tr,te=split(self.docs,m,1601);self.assertEqual(len(tr)+len(te),2400);self.assertFalse({d.key for d in tr}&{d.key for d in te})
    def test_disjoint(self):
        tr,te=split(self.docs,'family',1601);self.assertFalse({d.family for d in tr}&{d.family for d in te})
    def test_overlap(self):self.assertGreater(self.stable[0]['overlap'],0)
    def test_group_balance(self):
        tr,te=split(self.docs,'family',1601);self.assertEqual(sum(d.label for d in te),len(te)/2)
    def test_invalid_mode(self):
        with self.assertRaises(ValueError):split(self.docs,'invalid',1)
    def test_invalid_group_label(self):
        bad=Document('unique',self.docs[0].family,1-self.docs[0].label,(),())
        with self.assertRaises(ValueError):split(self.docs+[bad],'family',1)
    def test_duplicate_key(self):
        with self.assertRaises(ValueError):split(self.docs+[self.docs[0]],'row',1)
    def test_content_no_metadata(self):self.assertNotIn('casefamily_',text(self.docs[0],'content'))
    def test_raw_metadata(self):self.assertIn('casefamily_',text(self.docs[0],'raw'))
    def test_shift(self):
        raw=text(self.docs[0],'content','new_vocabulary').split()
        self.assertFalse(set(raw)&set(STRONG+WEAK))
        self.assertTrue(set(raw)&set(NEW_STRONG+NEW_WEAK))
    def test_mixed(self):
        for d in [self.docs[0],self.docs[10]]:
            self.assertEqual(text(d,'content','mixed_vocabulary'),text(d,'content','new_vocabulary' if int(d.family[1:])%2==0 else 'stable'))
    def test_metrics(self):
        for r in self.stable:
            self.assertEqual(r['tn']+r['fp']+r['fn']+r['tp'],r['test'])
            self.assertTrue(0<=r['auc']<=1 and 0<=r['ap']<=1)
    def test_examples(self):
        r=self.stable[2]
        self.assertEqual(len(r['examples']),12);self.assertFalse(any(x['seen_family'] for x in r['examples']))
    def test_fixture_memorization(self):self.assertGreater(self.stable[0]['balanced_accuracy']-self.stable[2]['balanced_accuracy'],.15)
    def test_group_shift(self):
        r=suite(700,'new_vocabulary');self.assertLess(r[2]['balanced_accuracy'],.6);self.assertGreater(r[0]['balanced_accuracy'],.9)
    def test_deterministic_evaluation(self):self.assertEqual(self.stable,suite(700,'stable'))
    def test_complete_benchmark(self):
        with open('benchmark.json') as f:self.assertEqual(benchmark(),json.load(f))
class API(unittest.TestCase):
    c=TestClient(app)
    def test_assets(self):
        for path in ('/','/style.css','/ui.js'):self.assertEqual(self.c.get(path).status_code,200)
    def test_evaluate(self):
        r=self.c.get('/api/evaluate?seed=700&scenario=mixed_vocabulary').json()
        self.assertEqual(len(r['results']),4);self.assertEqual(r['results'][2]['overlap'],0)
    def test_bad(self):
        for p in ('scenario=bad','seed=-1'):self.assertEqual(self.c.get('/api/evaluate?'+p).status_code,422)
    def test_csv(self):
        rows=list(csv.DictReader(io.StringIO(self.c.get('/api/evidence.csv?scenario=new_vocabulary&view=content').text)))
        self.assertEqual(len(rows),2400)
        self.assertFalse({r['family'] for r in rows if r['cohort']=='train'}&{r['family'] for r in rows if r['cohort']=='test'})
        self.assertTrue(all('casefamily_' not in r['model_text'] for r in rows))
    def test_benchmark(self):self.assertEqual(self.c.get('/api/benchmark').json()['stable']['row_raw']['repeats'],20)
if __name__=='__main__':unittest.main()
