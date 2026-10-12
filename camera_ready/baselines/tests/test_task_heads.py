"""Finite objectives, head gradients and checkpoint agreement for both task heads."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/'src'))
from risk_models import Classifier, training_loss
from zdoubleprime_models import Regressor, objective
from tribe_inputs import build_tribes


class TaskHeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def fixture(self):
        torch.manual_seed(17)
        features = torch.randn(4, 7258)
        features[:, -2:] = torch.tensor([[1., 1.], [0., 0.], [1., 0.], [0., 1.]])
        features[features[:, -2] == 0, 88:3672] = 0
        features[features[:, -1] == 0, 3672:7256] = 0
        raw = dict(companies=[dict(company_id=str(i), name='Synthetic'+str(i)) for i in range(4)],
                   relations=[dict(source_company_id='0', target_company_id='1', type='investment', record_id='synthetic')],
                   evidence=[])
        tribes, _, _ = build_tribes(raw, ['0', '1', '2', '3'])
        data = dict(features={'Fin+TV': features.numpy()}, tribe=tribes,
                    graph=dict(edge_index=np.array([[0,1],[1,2],[2,3],[3,0]]),
                               edge_type=np.array([0,2,4,4]), edge_similarity=np.array([0.,0.,.5,.8], dtype=np.float32)))
        policy = json.loads((BASE/'configs/classification.json').read_text())
        settings = {n: dict(s, hidden=8, dropout=0., gat_heads=2, heads=2) for n, s in policy['models'].items()}
        return features, data, settings

    def test_classification_objectives_heads_and_state_reload(self):
        features, data, settings = self.fixture()
        for name, params in settings.items():
            with self.subTest(model=name):
                model = Classifier(name, data, params)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
                model.train()
                loss, _ = training_loss(model, features, torch.tensor([0,1]), torch.tensor([1,0]), torch.tensor([.7,1.3]), params)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                gradients = [p.grad for n,p in model.named_parameters() if 'head' in n and p.grad is not None]
                self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients))
                self.assertTrue(any(g.abs().sum() > 0 for g in gradients))
                optimizer.step()
                model.eval()
                restored = Classifier(name, data, params)
                restored.load_state_dict(model.state_dict(), strict=True); restored.eval()
                with torch.no_grad():
                    a, b = model(features), restored(features)
                self.assertEqual(a.shape, (4,2))
                torch.testing.assert_close(a,b)

    def test_regression_objectives_heads_and_state_reload(self):
        features, data, settings = self.fixture()
        for name, params in settings.items():
            with self.subTest(model=name):
                model = Regressor(name, data, params)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
                model.train()
                loss, _ = objective(model, features, torch.tensor([0,1]), torch.tensor([-.2,.3]), params)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                gradients = [p.grad for n,p in model.named_parameters() if 'head' in n and p.grad is not None]
                self.assertTrue(gradients and all(torch.isfinite(g).all() for g in gradients))
                self.assertTrue(any(g.abs().sum() > 0 for g in gradients))
                optimizer.step()
                model.eval()
                restored = Regressor(name, data, params)
                restored.load_state_dict(model.state_dict(), strict=True); restored.eval()
                with torch.no_grad(): a, b = model(features), restored(features)
                self.assertEqual(a.shape, (4,))
                torch.testing.assert_close(a,b)


if __name__ == '__main__': unittest.main()
