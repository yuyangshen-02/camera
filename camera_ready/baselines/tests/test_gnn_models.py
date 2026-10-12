import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

"""Actual Torch/PyG operator and optimization checks; no corporate-data scores."""
import copy
import unittest

import torch
from torch_geometric.nn import GATv2Conv, RGCNConv

from gnn_models import GraphRegressor, WeightedRGCNConv, message_weights, train_step


class GraphModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_non_competition_is_not_silenced(self):
        types = torch.arange(5)
        similarity = torch.tensor([0., 0., 0., 0., .3])
        torch.testing.assert_close(message_weights(types, similarity), torch.tensor([1., 1., 1., 1., .3]))
        with self.assertRaises(ValueError):
            message_weights(types, torch.tensor([0., 0., 0., 0., .2]))
        with self.assertRaises(ValueError):
            message_weights(types, torch.tensor([.2, 0., 0., 0., .8]))

    def test_unit_weights_match_official_rgcn_forward_and_gradients(self):
        torch.manual_seed(17)
        ours = WeightedRGCNConv(3, 4).double()
        official = RGCNConv(3, 4, num_relations=5, aggr="mean").double()
        with torch.no_grad():
            official.weight.copy_(ours.weight)
            official.root.copy_(ours.root)
            official.bias.copy_(ours.bias)
        edges = torch.tensor([[0, 1, 2, 3, 0, 2, 1, 4], [1, 2, 1, 1, 3, 3, 4, 0]])
        types = torch.tensor([0, 1, 0, 0, 2, 3, 4, 4])
        x1 = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        result1 = ours(x1, edges, types, torch.ones(len(types), dtype=torch.float64))
        result2 = official(x2, edges, types)
        torch.testing.assert_close(result1, result2, rtol=1e-10, atol=1e-10)
        result1.square().sum().backward()
        result2.square().sum().backward()
        torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-10, atol=1e-10)
        for field in ["weight", "root", "bias"]:
            torch.testing.assert_close(getattr(ours, field).grad, getattr(official, field).grad, rtol=1e-10, atol=1e-10)

    def test_direction_and_competition_strength(self):
        layer = WeightedRGCNConv(1, 1)
        with torch.no_grad():
            layer.weight.fill_(1)
            layer.root.zero_()
            layer.bias.zero_()
        x = torch.tensor([[10.], [20.], [30.]])
        edges, types = torch.tensor([[0], [1]]), torch.tensor([4])
        weak = layer(x, edges, types, torch.tensor([.3]))
        strong = layer(x, edges, types, torch.tensor([1.]))
        torch.testing.assert_close(weak, torch.tensor([[0.], [3.], [0.]]))
        torch.testing.assert_close(strong, torch.tensor([[0.], [10.], [0.]]))
        reverse = layer(x, edges.flip(0), types, torch.tensor([.3]))
        torch.testing.assert_close(reverse, torch.tensor([[6.], [0.], [0.]]))

    def test_five_relations_are_separate_and_root_handles_isolates(self):
        layer = WeightedRGCNConv(1, 1)
        with torch.no_grad():
            layer.weight[:, 0, 0].copy_(torch.tensor([1., 2., 3., 4., 5.]))
            layer.root.fill_(2)
            layer.bias.fill_(1)
        x = torch.tensor([[1.], [2.], [3.]])
        # Two distinct relation channels on the same directed company pair.
        result = layer(x, torch.tensor([[0, 0], [1, 1]]), torch.tensor([0, 2]), torch.ones(2))
        torch.testing.assert_close(result, torch.tensor([[3.], [9.], [7.]]))

    def test_relation_mean_divides_by_edge_count(self):
        layer = WeightedRGCNConv(1, 1)
        with torch.no_grad():
            layer.weight.fill_(1)
            layer.root.zero_()
            layer.bias.zero_()
        result = layer(torch.tensor([[10.], [20.], [30.]]), torch.tensor([[0, 1], [2, 2]]),
                       torch.tensor([4, 4]), torch.tensor([.3, 1.]))
        self.assertAlmostEqual(result[2].item(), 11.5)

    def test_gat_attention_uses_scalar_weight_and_isolates_are_finite(self):
        torch.manual_seed(23)
        layer = GATv2Conv(4, 2, heads=2, edge_dim=1, fill_value=1., dropout=0.)
        x = torch.randn(4, 4)
        edges = torch.tensor([[0, 1], [2, 2]])
        types = torch.tensor([4, 0])
        weak = message_weights(types, torch.tensor([.3, 0.]))[:, None]
        strong = message_weights(types, torch.tensor([1., 0.]))[:, None]
        a, b = layer(x, edges, edge_attr=weak), layer(x, edges, edge_attr=strong)
        self.assertGreater((a[2] - b[2]).abs().max().item(), 1e-6)
        torch.testing.assert_close(a[[0, 1, 3]], b[[0, 1, 3]])
        no_edges = layer(x, torch.empty(2, 0, dtype=torch.long), edge_attr=torch.empty(0, 1))
        self.assertTrue(torch.isfinite(no_edges).all())

    def test_both_models_train_and_heldout_labels_cannot_affect_update(self):
        torch.manual_seed(42)
        features = torch.randn(8, 10)
        edges = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 0]])
        types = torch.tensor([0, 1, 2, 3, 4, 4, 0, 1])
        weights = message_weights(types, torch.tensor([0., 0., 0., 0., .5, .9, 0., 0.]))
        train = torch.tensor([0, 2, 4, 6])
        target = torch.linspace(-1., 1., 8)
        changed = target.clone()
        changed[torch.tensor([1, 3, 5, 7])] = float("nan")
        for name in ["gatv2", "rgcn"]:
            with self.subTest(model=name):
                model = GraphRegressor(name, 10, hidden=8, dropout=0., heads=2)
                other = copy.deepcopy(model)
                opt = torch.optim.AdamW(model.parameters(), lr=.01)
                opt2 = torch.optim.AdamW(other.parameters(), lr=.01)
                first, gradient = train_step(model, opt, features, edges, types, weights, train, target[train])
                equivalent, _ = train_step(other, opt2, features, edges, types, weights, train, changed[train])
                self.assertEqual(first, equivalent)
                self.assertGreater(gradient, 0)
                for a, b in zip(model.parameters(), other.parameters()):
                    torch.testing.assert_close(a, b)
                for _ in range(30):
                    last, _ = train_step(model, opt, features, edges, types, weights, train, target[train])
                self.assertLess(last, first)
                model.eval()
                self.assertTrue(torch.isfinite(model(features, edges, types, weights)).all())

    def test_nonfinite_training_targets_rejected(self):
        model = GraphRegressor("rgcn", 2, hidden=4, dropout=0., heads=1)
        optimizer = torch.optim.AdamW(model.parameters())
        with self.assertRaises(ValueError):
            train_step(model, optimizer, torch.ones(3, 2), torch.empty(2, 0, dtype=torch.long),
                       torch.empty(0, dtype=torch.long), torch.empty(0), torch.tensor([0]), torch.tensor([float("nan")]))


if __name__ == "__main__":
    unittest.main()
