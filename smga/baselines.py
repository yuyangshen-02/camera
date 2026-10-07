"""Comparable Qwen baselines for parameter-efficient and output-only fusion."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .adapter import SMGAAdapter, SMGAConfig
from .data import GraphBatch
from .qwen import validate_marker_positions, validate_sequence_layout


class LowRankLinear(nn.Module):
    """Frozen linear projection with a trainable, zero-start low-rank branch."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.lora_a = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32, device=base.weight.device)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32, device=base.weight.device)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)
        self.scale = float(alpha) / rank

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base = self.base(inputs)
        update = self.lora_b(self.lora_a(inputs.to(self.lora_a.weight.dtype))) * self.scale
        return base + update.to(base.dtype)


class QwenLoRAClassifier(nn.Module):
    """Qwen-only LoRA baseline (q/v projections plus a decision-token head)."""

    def __init__(self, backbone: nn.Module, num_classes: int, rank: int = 8, alpha: float = 16.0, prediction_task: str = "classification") -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.backbone = backbone
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        layers = backbone.model.language_model.layers
        decoder_width = layers[0].self_attn.q_proj.in_features
        devices = {layer.self_attn.q_proj.weight.device for layer in layers}
        devices.add(backbone.model.visual.patch_embed.proj.weight.device)
        if len(devices) != 1:
            raise ValueError("Qwen LoRA baseline requires the vision tower and decoder on one device")
        for layer in layers:
            layer.self_attn.q_proj = LowRankLinear(layer.self_attn.q_proj, rank, alpha)
            layer.self_attn.v_proj = LowRankLinear(layer.self_attn.v_proj, rank, alpha)
        self.classifier = nn.Linear(decoder_width, num_classes, device=next(backbone.parameters()).device)
        self.num_classes = num_classes
        self.prediction_task = prediction_task
        self.graph_depth = 0
        self.insert_layers: list[int] = []
        self.adapter = None
        self.smga_config = None
        self.backbone_identifier = getattr(getattr(backbone, "config", None), "_name_or_path", None)
        self.marker_token_ids: tuple[int, int] | None = None
        self._model_device = next(backbone.model.language_model.layers[0].self_attn.q_proj.parameters()).device
        self.backbone.eval()

    def forward(self, graph_batch: GraphBatch, **qwen_inputs: Any) -> dict[str, Any]:
        if "input_ids" not in qwen_inputs:
            raise ValueError("Qwen processor inputs must include input_ids")
        validate_sequence_layout(graph_batch, qwen_inputs["input_ids"])
        if self.marker_token_ids is not None:
            validate_marker_positions(graph_batch, qwen_inputs["input_ids"], self.marker_token_ids)
        device = self._model_device
        qwen_inputs = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in qwen_inputs.items()}
        hidden = self.backbone.model(**qwen_inputs, output_hidden_states=False, return_dict=True, use_cache=False).last_hidden_state
        row = torch.arange(graph_batch.num_companies, device=hidden.device)
        decision = hidden[row, graph_batch.decision_positions.to(hidden.device)]
        logits = self.classifier(decision.to(self.classifier.weight.dtype))
        result = {"logits": logits, "alignment_loss": logits.sum() * 0.0}
        if self.prediction_task == "regression":
            result["predictions"] = logits.float().squeeze(-1)
        else:
            result["probabilities"] = torch.softmax(logits.float(), dim=-1)
        return result

    def train(self, mode: bool = True) -> "QwenLoRAClassifier":
        super().train(mode)
        self.backbone.eval()
        return self

    def set_marker_token_ids(self, marker_token_ids: tuple[int, int]) -> None:
        if len(marker_token_ids) != 2 or min(marker_token_ids) < 0 or marker_token_ids[0] == marker_token_ids[1]:
            raise ValueError("company and decision marker IDs must be distinct non-negative integers")
        self.marker_token_ids = tuple(map(int, marker_token_ids))


class QwenOutputGraph(nn.Module):
    """Frozen Qwen followed by a graph adapter and classifier at the output."""

    def __init__(self, backbone: nn.Module, adapter: SMGAAdapter) -> None:
        super().__init__()
        self.backbone = backbone
        self.adapter = adapter
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        for module in (adapter.classifier, adapter.fusion_gate, adapter.layer_up):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        layers = backbone.model.language_model.layers
        decoder_width = layers[0].self_attn.q_proj.in_features
        if adapter.config.hidden_size != decoder_width:
            raise ValueError(f"SMGA hidden_size {adapter.config.hidden_size} does not match Qwen decoder width {decoder_width}")
        devices = {layer.self_attn.q_proj.weight.device for layer in layers}
        devices.add(backbone.model.visual.patch_embed.proj.weight.device)
        if len(devices) != 1:
            raise ValueError("output-fusion baseline requires the vision tower and decoder on one device")
        device = next(iter(devices))
        adapter.to(device)
        self.classifier = nn.Linear(adapter.config.hidden_size + adapter.config.graph_width, adapter.config.num_classes, device=device)
        self.graph_depth = adapter.config.graph_depth
        self.insert_layers: list[int] = []
        self.smga_config = adapter.config
        self.backbone_identifier = getattr(getattr(backbone, "config", None), "_name_or_path", None)
        self.marker_token_ids: tuple[int, int] | None = None
        self.backbone.eval()

    def forward(self, graph_batch: GraphBatch, **qwen_inputs: Any) -> dict[str, Any]:
        if "input_ids" not in qwen_inputs:
            raise ValueError("Qwen processor inputs must include input_ids")
        validate_sequence_layout(graph_batch, qwen_inputs["input_ids"])
        if self.marker_token_ids is not None:
            validate_marker_positions(graph_batch, qwen_inputs["input_ids"], self.marker_token_ids)
        device = self.classifier.weight.device
        qwen_inputs = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in qwen_inputs.items()}
        graph_batch = graph_batch.to(device)
        # Output-level fusion compares a frozen VLM representation with a
        # separate graph representation; it has no insertion-time paired path.
        graph_batch.pairs = graph_batch.pairs[:0]
        graph_batch.pair_weights = graph_batch.pair_weights[:0]
        graph_batch.pair_event_ids = []
        if graph_batch.pair_justifications is not None:
            graph_batch.pair_justifications = []
        hidden = self.backbone.model(**qwen_inputs, output_hidden_states=False, return_dict=True, use_cache=False).last_hidden_state
        graph_output = self.adapter(graph_batch, layer_hidden=hidden)
        row = torch.arange(graph_batch.num_companies, device=hidden.device)
        decision = hidden[row, graph_batch.decision_positions.to(hidden.device)]
        logits = self.classifier(torch.cat((decision.float(), graph_output.company_states.float()), dim=-1))
        result = {
            "logits": logits,
            "alignment_loss": logits.sum() * 0.0,
            "graph_outputs": [graph_output],
        }
        if self.adapter.config.prediction_task == "regression":
            result["predictions"] = logits.float().squeeze(-1)
        else:
            result["probabilities"] = torch.softmax(logits.float(), dim=-1)
        return result

    def train(self, mode: bool = True) -> "QwenOutputGraph":
        super().train(mode)
        self.backbone.eval()
        return self

    def set_marker_token_ids(self, marker_token_ids: tuple[int, int]) -> None:
        if len(marker_token_ids) != 2 or min(marker_token_ids) < 0 or marker_token_ids[0] == marker_token_ids[1]:
            raise ValueError("company and decision marker IDs must be distinct non-negative integers")
        self.marker_token_ids = tuple(map(int, marker_token_ids))
