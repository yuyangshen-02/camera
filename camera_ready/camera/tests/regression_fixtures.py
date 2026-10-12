import unittest
import torch
from smga.data import make_synthetic_batch

class ToyRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Linear(4, 1)
        self.graph_depth = 1
        self.insert_layers = []
        self.adapter = None
        self.smga_config = None
        self.marker_token_ids = None
        self.backbone_identifier = "synthetic-test-only"

    def forward(self, graph_batch, **kwargs):
        x = torch.zeros(graph_batch.num_companies, 4)
        rows = graph_batch.item_modality == 0
        x.index_add_(0, graph_batch.item_company[rows], torch.nan_to_num(graph_batch.financial[rows]))
        predictions = self.classifier(x).squeeze(-1)
        return {"predictions": predictions, "alignment_loss": predictions.sum() * 0}

class RegressionTests(unittest.TestCase):
    def graph(self):
            g = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=12)
            g.target_task = "regression"
            g.labels.fill_(-1)
            g.target_values = torch.arange(-6, 6, dtype=torch.float64)
            return g

