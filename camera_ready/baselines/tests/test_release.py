"""Scientific boundaries and portable release behavior, using synthetic data only."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
from financial_features import aggregate_finance
from infer_bundle import verify_code
from make_main_tables import BASE_KEYS, COHORTS, FORMULAS, METRICS, TASKS, merge_reports
from prepare_context import CACHE_FILES, checked_caches, checked_sync
from prepare_zdoubleprime import score
from zchina_classification import categorical_labels, classification_metrics
from zdoubleprime_prediction_io import predictions, read_predictions, value


def reports():
    result = {}
    for task in TASKS:
        keys = list(BASE_KEYS) + ([(FORMULAS[task], "Fin*")] if task in FORMULAS else [])
        rows = []
        for name, modality in keys:
            graph = name not in {"lr", "rf", "xgb"} and not name.endswith("_formula")
            row = dict(model=name, modality=modality, use_graph=graph, epochs=15 if graph else None,
                       test_count=COHORTS[task], n_runs=1 if name == 'lr' or name.endswith('_formula') else 3,
                       seeds=[] if name.endswith('_formula') else [17] if name == 'lr' else [17, 23, 42])
            row.update({k: dict(mean=.7 if k != "r2" else -3., std=0. if row['n_runs'] == 1 else .02) for k in METRICS[task]})
            rows.append(row)
        manifest = dict(neural_epochs=15, positive_class=1, decision_threshold=.5,
                        neural_training_budget_epochs=15, classification_rule=dict(thresholds=[.5], equality_class='upper', positive_class=0),
                        threshold=1.1, risk_positive_class=1)
        result[task] = dict(manifest=manifest, policy=dict(neural_epochs=15), rows=rows)
    return result


class ReleaseTests(unittest.TestCase):
    def test_zchina_boundary_and_ranking_orientation(self):
        rule = json.loads((BASE/'configs/zchina_rule.json').read_text())
        points = [np.nextafter(.5, -np.inf), .5, np.nextafter(.5, np.inf)]
        self.assertEqual(categorical_labels(points, rule).tolist(), [0, 1, 1])
        m, _, _ = classification_metrics([0., 1., -.2, 2.], [.1, 1.2, -.1, 3.], rule)
        self.assertEqual(m['auc'], 1.)
        self.assertEqual(m['f1'], 1.)

    def test_zdoubleprime_formula_and_missing_interest(self):
        balance = dict(TOTAL_ASSETS='100', TOTAL_LIABILITIES='50', TOTAL_CURRENT_ASSETS='40',
                       TOTAL_CURRENT_LIAB='20', SURPLUS_RESERVE='5', UNASSIGN_RPOFIT='5',
                       TOTAL_EQUITY='50', reportDate='2024-09-30', CURRENCY='CNY')
        income = dict(TOTAL_PROFIT='10', FE_INTEREST_EXPENSE='2', reportDate='2024-09-30', CURRENCY='CNY')
        self.assertAlmostEqual(score(balance, income)[0], 3.4944)
        self.assertIsNone(score(balance, dict(income, FE_INTEREST_EXPENSE=''))[0])
        self.assertIsNone(score(dict(balance, TOTAL_LIABILITIES='0'), income)[0])
        self.assertIsNone(score(balance, dict(income, reportDate='2024-06-30'))[0])
        scaled = lambda row: {k: str(float(v)*1000) if k not in {'reportDate', 'CURRENCY'} else v for k, v in row.items()}
        self.assertEqual(score(scaled(balance), scaled(income))[0], score(balance, income)[0])

    def test_zdoubleprime_boundary_auc_and_f1(self):
        from evaluate_zdoubleprime import metrics
        below = np.nextafter(1.1, -np.inf)
        m = metrics([below, 1.1, 2.], [below, 1.1, 2.])
        self.assertEqual(m['positive'], 1)
        self.assertEqual(m['confusion_matrix'], [[2, 0], [0, 1]])
        self.assertEqual(m['auc'], 1.)

    def test_financial_missing_fields_do_not_dilute_observed_means(self):
        x, counts = aggregate_finance([[2., 500.], [6., 10.]], [[1, 0], [1, 1]], [0, 0], 2)
        np.testing.assert_array_equal(x, [[4., 10., 1., 1.], [0., 0., 0., 0.]])
        np.testing.assert_array_equal(counts, [[2, 1], [0, 0]])

    def test_new_and_preserved_csv_formats(self):
        data = dict(test_rows=np.array([0, 1]), company_ids=['A', 'B'], targets=np.array([.2, 1.1]))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'scores.csv'
            predictions(path, data, np.array([.4, 1.1]))
            self.assertNotIn('np.float64(', path.read_text())
            np.testing.assert_array_equal(read_predictions(path, data), [.4, 1.1])
        self.assertEqual(value('np.float64(1.1)'), 1.1)
        with self.assertRaises(ValueError): value('__import__("os").getcwd()')
        with self.assertRaises(ValueError): value('nan')

    def test_tables_preserve_exact_metrics_and_task_cohorts(self):
        inputs = reports()
        before = copy.deepcopy(inputs)
        rows = merge_reports(inputs)
        self.assertEqual(inputs, before)
        self.assertEqual(len(rows), 13)
        for row in rows:
            for task, source in row['targets'].items():
                if source is not None:
                    original = next(r for r in inputs[task]['rows'] if (r['model'], r['modality']) == (row['model'], row['modality']))
                    self.assertEqual(source, original)
                    self.assertEqual(source['test_count'], COHORTS[task])
        self.assertIsNone(rows[0]['targets']['Audit'])

    def test_tables_refuse_mixed_epochs_cohorts_or_missing_seeds(self):
        for field, change in [('epochs', 200), ('test_count', 1034), ('seeds', [17, 23])]:
            inputs = reports()
            row = next(r for r in inputs['Zdoubleprime']['rows'] if r['use_graph'])
            row[field] = change
            with self.subTest(field=field), self.assertRaises(ValueError): merge_reports(inputs)
        inputs = reports(); inputs['Audit']['rows'].pop()
        with self.assertRaises(ValueError): merge_reports(inputs)

    def test_context_checks_every_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); expected = {}
            for name, rel in CACHE_FILES.items():
                p = root/rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(name.encode())
                expected[name] = hashlib.sha256(name.encode()).hexdigest()
            policy = dict(expected_cache_sha256=expected)
            self.assertEqual(set(checked_caches(root, policy)), set(CACHE_FILES))
            (root/CACHE_FILES['finance']).write_bytes(b'changed')
            with self.assertRaises(ValueError): checked_caches(root, policy)

    def test_sync_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/'sync'; root.mkdir()
            outside = Path(d)/'outside'; outside.write_bytes(b'content')
            (root/'manifest.json').write_text(json.dumps(dict(files_sha256={'../outside': hashlib.sha256(b'content').hexdigest()})))
            with self.assertRaises(ValueError): checked_sync(root)

    def test_handoff_code_verification_refuses_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); code = root/'code'; code.mkdir()
            script = code/'predict_zdoubleprime_exported_v2.py'; script.write_bytes(b'# pinned code\n')
            (root/'file_manifest.json').write_text(json.dumps(dict(files=[dict(path=str(script.relative_to(root)), bytes=script.stat().st_size,
                 sha256=hashlib.sha256(script.read_bytes()).hexdigest())])))
            self.assertEqual(verify_code(root, 'zdoubleprime'), script.resolve())
            script.write_bytes(b'# changed code\n')
            with self.assertRaises(ValueError): verify_code(root, 'zdoubleprime')

    def test_launcher_covers_only_existing_final_scripts(self):
        spec = importlib.util.spec_from_file_location('baseline_release_launcher', BASE/'run.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        for action in module.ACTIONS:
            argv, env = module.command(action, ['--', '--help'])
            self.assertTrue(Path(argv[1]).is_file())
            self.assertEqual(argv[2:], ['--help'])
            self.assertIn(str(BASE/'src'), env['PYTHONPATH'])
        with self.assertRaises(ValueError): module.command('old-campaign', [])


if __name__ == '__main__': unittest.main()
