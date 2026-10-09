import copy
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from smga.adapter import SMGAAdapter, SMGAConfig
from smga.batching import chunk_inputs, length_buckets
from smga.data import FINANCE, VISION, make_synthetic_batch
from smga.qwen import QwenSMGA


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.q_proj = torch.nn.Linear(16, 16, bias=False)

    def forward(self, hidden, **kwargs):
        return (hidden + torch.tanh(self.self_attn.q_proj(hidden)),)


class Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = torch.nn.Module()
        self.language_model.embed_tokens = torch.nn.Embedding(64, 16)
        self.language_model.layers = torch.nn.ModuleList([Layer() for _ in range(4)])
        self.language_model.norm = torch.nn.LayerNorm(16)
        self.visual = torch.nn.Module()
        self.visual.patch_embed = torch.nn.Module()
        self.visual.patch_embed.proj = torch.nn.Conv2d(3, 3, 1)
        self.visual.merger = torch.nn.Linear(16, 16)

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def forward(self, input_ids, **kwargs):
        hidden = self.get_input_embeddings()(input_ids)
        for layer in self.language_model.layers:
            hidden = layer(hidden, attention_mask=kwargs.get("attention_mask"))[0]
        return SimpleNamespace(last_hidden_state=self.language_model.norm(hidden))


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Core()
        self.config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))

    def gradient_checkpointing_enable(self, **kwargs):
        pass


class BatchingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.graph = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=7)
        g = self.graph
        g.company_positions = torch.full((12,), 10, dtype=torch.long)
        g.decision_positions = torch.full((12,), 11, dtype=torch.long)
        g.evidence_ids = [f"e{i}" for i in range(g.num_items)]
        g.early_feature_mask = g.item_modality != FINANCE
        self.lengths = [12 + i % 3 for i in range(12)]
        self.ids = torch.randint(0, 60, (12, 14))
        self.ids[:, 10], self.ids[:, 11] = 62, 63
        mask = torch.arange(14)[None, :] < torch.tensor(self.lengths)[:, None]
        self.inputs = {"input_ids": self.ids, "attention_mask": mask.long()}
        vision = torch.nonzero(g.item_modality == VISION).flatten()
        g.item_spans[vision] = torch.tensor([6, 10])
        g.image_indices[vision] = torch.arange(len(vision))
        if len(vision):
            self.inputs["image_grid_thw"] = torch.tensor([[1, 2, 2]] * len(vision))
            self.inputs["pixel_values"] = torch.arange(len(vision) * 4).float()[:, None]
        self.config = SMGAConfig(financial_fields=4, hidden_size=16, graph_width=8, relation_rank=2)

    def test_buckets_cover_each_company_and_preserve_image_order(self):
        buckets = length_buckets(self.lengths, 42)
        self.assertEqual(sorted(sum(buckets, [])), list(range(12)))
        self.assertTrue(all(len(b) * max(self.lengths[i] for i in b) <= 42 for b in buckets))
        chunks = chunk_inputs(self.graph, self.inputs, self.lengths, 42)
        self.assertEqual(sorted(row for c in chunks for row in c["evidence_rows"]), list(range(self.graph.num_items)))
        for c in chunks:
            vision = [row for row in c["evidence_rows"] if int(self.graph.item_modality[row]) == VISION]
            if vision:
                occurrence_order = sorted(vision, key=lambda i: (int(self.graph.item_company[i]), int(self.graph.item_spans[i, 0])))
                expected = torch.cat([self.inputs["pixel_values"][int(self.graph.image_indices[i])*4:int(self.graph.image_indices[i])*4+4] for i in occurrence_order])
                torch.testing.assert_close(c["inputs"]["pixel_values"], expected)
            self.assertEqual(c["graph"].company_ids, [self.graph.company_ids[i] for i in c["company_rows"]])
        with self.assertRaises(ValueError):
            length_buckets([20], 10)

    def test_evidence_table_order_does_not_reorder_native_image_occurrences(self):
        graph = copy.deepcopy(self.graph)
        graph.item_company = graph.num_companies - 1 - graph.item_company
        vision = torch.nonzero(graph.item_modality == VISION).flatten().tolist()
        occurrence_order = sorted(vision, key=lambda i: (int(graph.item_company[i]), int(graph.item_spans[i, 0])))
        grids, patches = [], []
        for image_index, row in enumerate(occurrence_order):
            graph.image_indices[row] = image_index
            grid = [1, 2, 2 * (image_index + 1)]
            grids.append(grid)
            patches.append(torch.full((4 * (image_index + 1), 1), float(image_index)))
        inputs = {**self.inputs, "image_grid_thw": torch.tensor(grids), "pixel_values": torch.cat(patches)}
        self.assertNotEqual(vision, occurrence_order)
        for chunk in chunk_inputs(graph, inputs, self.lengths, 42):
            local_order = sorted([i for i in range(chunk["graph"].num_items) if int(chunk["graph"].item_modality[i]) == VISION],
                                 key=lambda i: (int(chunk["graph"].item_company[i]), int(chunk["graph"].item_spans[i, 0])))
            expected_ids = [int(graph.image_indices[chunk["evidence_rows"][i]]) for i in local_order]
            if not expected_ids:
                continue
            torch.testing.assert_close(chunk["inputs"]["image_grid_thw"], inputs["image_grid_thw"][expected_ids])
            torch.testing.assert_close(chunk["inputs"]["pixel_values"], torch.cat([patches[i] for i in expected_ids]))
            self.assertEqual(chunk["graph"].image_indices[local_order].tolist(), list(range(len(local_order))))

    def test_global_graph_logits_and_gradients_match_unbucketed_execution(self):
        for checkpointing in (False, True):
            full = QwenSMGA(Backbone(), SMGAAdapter(self.config), [2], gradient_checkpointing=checkpointing)
            chunked = QwenSMGA(Backbone(), SMGAAdapter(self.config), [2], gradient_checkpointing=checkpointing)
            torch.nn.init.normal_(full.adapter.layer_up[0].weight, std=0.03)
            chunked.load_state_dict(full.state_dict())
            full.set_marker_token_ids((62, 63))
            chunked.set_marker_token_ids((62, 63))
            full.train()
            chunked.train()
            chunks = chunk_inputs(self.graph, self.inputs, self.lengths, 42)
            a = full(copy.deepcopy(self.graph), **self.inputs)
            b = chunked(copy.deepcopy(self.graph), qwen_chunks=chunks)
            torch.testing.assert_close(a["logits"], b["logits"], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(a["alignment_loss"], b["alignment_loss"])
            for output in (a, b):
                (output["logits"][self.graph.train_mask].square().sum() + output["alignment_loss"]).backward()
            parameters = dict(chunked.named_parameters())
            for name, parameter in full.named_parameters():
                other = parameters[name]
                if parameter.grad is None:
                    self.assertIsNone(other.grad, name)
                else:
                    torch.testing.assert_close(parameter.grad, other.grad, atol=2e-6, rtol=2e-5, msg=name)
            self.assertTrue(all(p.grad is None for p in chunked.backbone.parameters()))
            chunked.finish_backward()
            full.close()
            chunked.close()

    def test_incomplete_bucket_coverage_fails_before_encoding(self):
        model = QwenSMGA(Backbone(), SMGAAdapter(self.config), [2])
        chunks = chunk_inputs(self.graph, self.inputs, self.lengths, 42)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            model(self.graph, qwen_chunks=chunks[:-1])
        model.close()

    def test_native_qwen_attention_rope_and_gradients_match(self):
        try:
            from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
        except ImportError:
            self.skipTest("optional Qwen dependencies unavailable")
        config = Qwen2VLConfig(
            text_config={"vocab_size": 64, "hidden_size": 16, "intermediate_size": 32,
                         "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 2,
                         "max_position_embeddings": 128,
                         "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]}},
            vision_config={"depth": 1, "embed_dim": 16, "hidden_size": 16, "num_heads": 2},
        )
        full = QwenSMGA(Qwen2VLForConditionalGeneration(config), SMGAAdapter(self.config), [2],
                        gradient_checkpointing=True)
        chunked = QwenSMGA(Qwen2VLForConditionalGeneration(config), SMGAAdapter(self.config), [2],
                           gradient_checkpointing=True)
        torch.nn.init.normal_(full.adapter.layer_up[0].weight, std=0.03)
        chunked.load_state_dict(full.state_dict())
        full.train()
        chunked.train()
        chunks = chunk_inputs(self.graph, self.inputs, self.lengths, 42)
        # Precomputed image vectors exercise graph fusion; this text-only tiny
        # backbone checks native causal attention, RoPE and checkpoint replay.
        text_inputs = {k: v for k, v in self.inputs.items() if k in ("input_ids", "attention_mask")}
        for chunk in chunks:
            chunk["inputs"] = {k: v for k, v in chunk["inputs"].items() if k in text_inputs}
        a = full(copy.deepcopy(self.graph), **text_inputs)
        b = chunked(copy.deepcopy(self.graph), qwen_chunks=chunks)
        torch.testing.assert_close(a["logits"], b["logits"], atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(a["graph_outputs"][0].company_states, b["graph_outputs"][0].company_states)
        for output in (a, b):
            (output["logits"][self.graph.train_mask].square().sum() + output["alignment_loss"]).backward()
        other = dict(chunked.named_parameters())
        for name, parameter in full.named_parameters():
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, other[name].grad, atol=5e-6, rtol=5e-5, msg=name)
        full.close()
        chunked.close()

    def test_native_multimodal_images_match_with_reordered_evidence_and_variable_grids(self):
        try:
            from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
        except ImportError:
            self.skipTest("optional Qwen dependencies unavailable")
        graph = copy.deepcopy(self.graph)
        graph.item_company = graph.num_companies - 1 - graph.item_company
        graph.early_feature_mask.zero_()
        vision_rows = torch.nonzero(graph.item_modality == VISION).flatten().tolist()
        occurrence_order = sorted(vision_rows, key=lambda row: int(graph.item_company[row]))
        grids, pixels, image_by_owner = [], [], {}
        for image_index, row in enumerate(occurrence_order):
            graph.image_indices[row] = image_index
            image_by_owner[int(graph.item_company[row])] = (row, image_index + 1)
            grids.append([1, 2, 2 * (image_index + 1)])
            pixels.append(torch.randn(4 * (image_index + 1), 24))
        sequences = []
        for owner in range(graph.num_companies):
            sequence = [7, 8, 9, 10, 11, 12]
            if owner in image_by_owner:
                row, image_tokens = image_by_owner[owner]
                sequence += [52] + [51] * image_tokens + [53]
                graph.item_spans[row] = torch.tensor([7, 7 + image_tokens])
            graph.company_positions[owner], graph.decision_positions[owner] = len(sequence), len(sequence) + 1
            sequences.append(sequence + [62, 63])
        lengths = [len(sequence) for sequence in sequences]
        ids = torch.zeros(graph.num_companies, max(lengths), dtype=torch.long)
        masks = torch.zeros_like(ids)
        for row, sequence in enumerate(sequences):
            ids[row, :len(sequence)] = torch.tensor(sequence)
            masks[row, :len(sequence)] = 1
        inputs = {"input_ids": ids, "attention_mask": masks,
                  "image_grid_thw": torch.tensor(grids), "pixel_values": torch.cat(pixels)}
        config = Qwen2VLConfig(
            image_token_id=51, video_token_id=50, vision_start_token_id=52, vision_end_token_id=53,
            text_config={"vocab_size":64, "hidden_size":16, "intermediate_size":32,
                         "num_hidden_layers":4, "num_attention_heads":2, "num_key_value_heads":2,
                         "max_position_embeddings":128,
                         "rope_scaling":{"rope_type":"default", "mrope_section":[1,1,2]}},
            vision_config={"depth":1, "embed_dim":16, "hidden_size":16, "num_heads":2,
                           "patch_size":2, "temporal_patch_size":2, "spatial_merge_size":2})
        full = QwenSMGA(Qwen2VLForConditionalGeneration(config), SMGAAdapter(self.config), [2], gradient_checkpointing=True)
        chunked = QwenSMGA(Qwen2VLForConditionalGeneration(config), SMGAAdapter(self.config), [2], gradient_checkpointing=True)
        torch.nn.init.normal_(full.adapter.layer_up[0].weight, std=0.03)
        chunked.load_state_dict(full.state_dict())
        full.train(); chunked.train()
        a = full(copy.deepcopy(graph), **inputs)
        b = chunked(copy.deepcopy(graph), qwen_chunks=chunk_inputs(graph, inputs, lengths, 42))
        torch.testing.assert_close(a["logits"], b["logits"], atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(a["graph_outputs"][0].company_states, b["graph_outputs"][0].company_states)
        for output in (a, b):
            (output["logits"][graph.train_mask].square().sum() + output["alignment_loss"]).backward()
        parameters = dict(chunked.named_parameters())
        for name, parameter in full.named_parameters():
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, parameters[name].grad, atol=5e-6, rtol=5e-5, msg=name)
        full.close(); chunked.close()

    def test_pooled_adapter_read_matches_native_span_means(self):
        adapter = SMGAAdapter(self.config)
        hidden = torch.randn(12, 14, 16)
        pooled = torch.zeros(self.graph.num_items, 16)
        for row in range(self.graph.num_items):
            if int(self.graph.item_modality[row]) != FINANCE:
                start, end = self.graph.item_spans[row].tolist()
                pooled[row] = hidden[int(self.graph.item_company[row]), start:end].mean(0)
        a = adapter(self.graph, layer_hidden=hidden)
        b = adapter(self.graph, pooled_hidden=pooled)
        for left, right in zip(a, b):
            torch.testing.assert_close(left, right)

    def test_bfloat16_pooling_preserves_pair_weight_precision(self):
        adapter = SMGAAdapter(replace(self.config, use_evidence_time=False))
        graph = copy.deepcopy(self.graph)
        graph.pair_weights.fill_(0.333)
        hidden = torch.randn(12, 14, 16).bfloat16()
        pooled = torch.zeros(graph.num_items, 16, dtype=hidden.dtype)
        for row in range(graph.num_items):
            if int(graph.item_modality[row]) != FINANCE:
                start, end = graph.item_spans[row].tolist()
                pooled[row] = hidden[int(graph.item_company[row]), start:end].mean(0)
        a = adapter(graph, layer_hidden=hidden)
        b = adapter(graph, pooled_hidden=pooled)
        for left, right in zip(a, b):
            torch.testing.assert_close(left, right)


if __name__ == "__main__":
    unittest.main()
