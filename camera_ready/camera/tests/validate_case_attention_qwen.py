"""Native, tiny Qwen2-VL check for all-layer C/D attention reconstruction."""

from __future__ import annotations

import torch
from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLTextConfig, Qwen2VLVisionConfig

from smga.adapter import SMGAAdapter, SMGAConfig
from smga.case_attention import CaseAttentionTrace
from smga.data import GraphBatch
from smga.qwen import QwenSMGA


def tiny_case() -> GraphBatch:
    return GraphBatch(
        company_ids=["TINY"],
        financial=torch.tensor([[1.0, 2.0], [0.0, 0.0]]),
        financial_mask=torch.tensor([[True, True], [False, False]]),
        item_company=torch.tensor([0, 0]),
        item_modality=torch.tensor([0, 1]),
        item_spans=torch.tensor([[-1, -1], [1, 2]]),
        item_age=torch.zeros(2),
        duplicate_count=torch.zeros(2),
        pairs=torch.empty((0, 2), dtype=torch.long),
        pair_weights=torch.empty(0),
        pair_event_ids=[],
        early_features=None,
        image_indices=torch.tensor([-1, -1]),
        edge_index=torch.empty((0, 2), dtype=torch.long),
        edge_type=torch.empty(0, dtype=torch.long),
        edge_similarity=torch.empty(0),
        labels=torch.tensor([0]),
        train_mask=torch.tensor([False]),
        val_mask=torch.tensor([False]),
        test_mask=torch.tensor([True]),
        company_positions=torch.tensor([2]),
        decision_positions=torch.tensor([3]),
        evidence_ids=["finance:test", "text:test"],
        evidence_sources=["financial.csv:1", "web:test"],
        relation_source_ids=[],
        evidence_content=[None, {"text": "test"}],
    )


def main() -> None:
    torch.manual_seed(7)
    text = Qwen2VLTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=28,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rope_scaling={"type": "default", "rope_type": "default", "mrope_section": [2, 1, 1]},
    )
    vision = Qwen2VLVisionConfig(
        depth=1,
        embed_dim=32,
        hidden_size=32,
        num_heads=4,
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    config = Qwen2VLConfig(text_config=text.to_dict(), vision_config=vision.to_dict(), image_token_id=80)
    config._attn_implementation = "sdpa"
    config.text_config._attn_implementation = "sdpa"
    backbone = Qwen2VLForConditionalGeneration(config).eval()
    model = QwenSMGA(
        backbone,
        SMGAAdapter(SMGAConfig(
            financial_fields=2,
            hidden_size=32,
            graph_width=8,
            relation_rank=4,
            graph_depth=1,
            num_insertions=1,
            use_evidence_time=False,
        )),
        [14],
    ).eval()
    model.set_marker_token_ids((5, 6))
    graph = tiny_case()
    inputs = {
        "input_ids": torch.tensor([[10, 11, 5, 6, 12, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0]]),
    }
    with torch.inference_mode():
        baseline = model(graph_batch=graph, **inputs)
        trace = CaseAttentionTrace(model, "TINY")
        try:
            observed = model(
                graph_batch=graph,
                attention_trace=trace,
                capture_case=True,
                case_target_id="TINY",
                **inputs,
            )
            replayed = model.replay_case_cache(observed["case_cache"], torch.ones(0))
        finally:
            trace.close()
    assert torch.allclose(baseline["logits"], observed["logits"], atol=1e-6, rtol=0)
    assert torch.allclose(observed["probabilities"][0], replayed["probabilities"], atol=1e-6, rtol=0)
    assert len(trace.records) == 28
    assert all(record["evidence_ids"] == ["text:test"] for record in trace.records)
    assert all(record["head_evidence_mass"].shape == (2, 4, 1) for record in trace.records)
    assert all(record["attention_masked_future_and_padding"] for record in trace.records)
    assert all(record["future_token_max_weight"] == 0 for record in trace.records)
    assert all(record["padding_token_max_weight"] == 0 for record in trace.records)
    assert all(record["target_batch_row"] == 0 for record in trace.records)
    assert all(record["target_global_row"] == 0 for record in trace.records)

    # Exercise the same collector through a one-company bucket whose local row
    # zero maps to a nonzero global graph row.
    bucket_trace = CaseAttentionTrace(model, "TINY")
    bucket_trace.set_context(graph, inputs, [7], [41, 42])
    ids = inputs["input_ids"]
    model._input_embeddings = model.backbone.model.get_input_embeddings()(ids)
    try:
        with torch.inference_mode(), model._call_context(graph, ids):
            model.backbone.model(**inputs, output_hidden_states=False, return_dict=True, use_cache=False)
    finally:
        model._input_embeddings = None
        bucket_trace.close()
    assert len(bucket_trace.records) == 28
    assert all(record["target_batch_row"] == 0 for record in bucket_trace.records)
    assert all(record["target_global_row"] == 7 for record in bucket_trace.records)
    assert all(record["evidence_ids"] == ["text:test"] for record in bucket_trace.records)
    model.close()
    print({
        "status": "passed",
        "native_layers": len(trace.records),
        "heads_per_layer": trace.records[0]["heads"],
        "trace_logits_max_error": float((baseline["logits"] - observed["logits"]).abs().max()),
        "all_one_cached_replay_probability_max_error": float((observed["probabilities"][0] - replayed["probabilities"]).abs().max()),
        "future_weight_max": max(r["future_token_max_weight"] for r in trace.records),
        "padding_weight_max": max(r["padding_token_max_weight"] for r in trace.records),
        "bucket_local_row": bucket_trace.records[0]["target_batch_row"],
        "bucket_global_row": bucket_trace.records[0]["target_global_row"],
    })


if __name__ == "__main__":
    main()
