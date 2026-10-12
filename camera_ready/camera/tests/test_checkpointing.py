import copy
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from smga.checkpointing import training_contract, save_recovery_checkpoint, load_recovery_checkpoint
from smga.regression import train_qwen_regression
import regression_fixtures as helpers


class StochasticRegressor(helpers.ToyRegressor):
    def forward(self, graph_batch, **kwargs):
        result = super().forward(graph_batch, **kwargs)
        result["predictions"] = F.dropout(result["predictions"], p=0.2, training=self.training)
        return result


class CheckpointingTests(unittest.TestCase):
    def graph(self):
        graph = helpers.RegressionTests().graph()
        graph.train_mask |= graph.val_mask
        graph.val_mask.zero_()
        return graph

    def test_interrupted_training_resumes_identical_weights_and_optimizer(self):
        graph = self.graph()
        training = {"epochs": 3, "batch_size": 2, "gradient_accumulation_steps": 2,
                    "checkpoint_selection": "final_epoch", "checkpoint_every_optimizer_steps": 1, "seed": 17}
        torch.manual_seed(123)
        initial = StochasticRegressor().state_dict()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            full = StochasticRegressor(); full.load_state_dict(initial)
            expected = train_qwen_regression(full, copy.deepcopy(graph), lambda _: {}, training, root / "full", torch.device("cpu"))
            interrupted = StochasticRegressor(); interrupted.load_state_dict(initial)
            calls = 0
            def provider(_):
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise RuntimeError("simulated interruption during accumulation")
                return {}
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                train_qwen_regression(interrupted, copy.deepcopy(graph), provider, training, root / "resumed", torch.device("cpu"))
            checkpoint = root / "resumed/latest_training_state.pt"
            state = torch.load(checkpoint, weights_only=True)
            self.assertEqual(state["progress"]["optimizer_steps"], 1)
            self.assertEqual(state["progress"]["next_window_start"], 4)
            self.assertFalse((root / "resumed/final_qwen_adapter.pt").exists())
            restored = StochasticRegressor()
            actual = train_qwen_regression(restored, copy.deepcopy(graph), lambda _: {},
                {**training, "resume_from": str(checkpoint)}, root / "resumed", torch.device("cpu"))
            self.assertEqual(actual["optimizer_steps"], expected["optimizer_steps"])
            self.assertEqual(actual["history"], expected["history"])
            self.assertEqual(actual["predictions"], expected["predictions"])
            for name, parameter in full.named_parameters():
                torch.testing.assert_close(parameter, dict(restored.named_parameters())[name], rtol=0, atol=0)
            reference = torch.load(root / "full/latest_training_state.pt", weights_only=True)
            recovered = torch.load(checkpoint, weights_only=True)
            for key, value in reference["optimizer_state_dict"]["state"].items():
                for field, expected_value in value.items():
                    actual_value = recovered["optimizer_state_dict"]["state"][key][field]
                    if isinstance(expected_value, torch.Tensor):
                        torch.testing.assert_close(expected_value, actual_value, rtol=0, atol=0)
                    else:
                        self.assertEqual(expected_value, actual_value)
            self.assertFalse(checkpoint.with_suffix(".pt.tmp").exists())

    def test_checkpoint_restores_python_numpy_and_torch_random_states(self):
        graph, model = self.graph(), StochasticRegressor()
        optimizer = torch.optim.AdamW(model.parameters())
        contract = training_contract(graph, {}, model)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.pt"
            save_recovery_checkpoint(path, model, optimizer, contract, {"step": 1})
            expected = random.random(), np.random.random(), torch.rand(5)
            load_recovery_checkpoint(path, model, optimizer, contract, torch.device("cpu"))
            self.assertEqual(random.random(), expected[0])
            self.assertEqual(np.random.random(), expected[1])
            torch.testing.assert_close(torch.rand(5), expected[2], rtol=0, atol=0)
            altered = copy.deepcopy(graph); altered.target_values[0] += 1
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_recovery_checkpoint(path, model, optimizer, training_contract(altered, {}, model), torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_optimizer_and_random_state_resume_identically(self):
        device = torch.device("cuda")
        graph = self.graph()
        reference = torch.nn.Linear(4, 1).to(device)
        optimizer = torch.optim.AdamW(reference.parameters())
        def step(model, opt):
            opt.zero_grad(set_to_none=True)
            prediction = model(torch.randn(8, 4, device=device))
            F.mse_loss(prediction, torch.randn(8, 1, device=device)).backward()
            opt.step()
        step(reference, optimizer)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cuda.pt"
            contract = training_contract(graph, {}, reference)
            save_recovery_checkpoint(path, reference, optimizer, contract, {"step":1})
            step(reference, optimizer)
            restored = torch.nn.Linear(4, 1).to(device)
            restored_optimizer = torch.optim.AdamW(restored.parameters())
            load_recovery_checkpoint(path, restored, restored_optimizer, training_contract(graph, {}, restored), device)
            step(restored, restored_optimizer)
            for expected, actual in zip(reference.parameters(), restored.parameters()):
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
