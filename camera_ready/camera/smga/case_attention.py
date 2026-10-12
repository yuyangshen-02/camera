"""Low-memory, query-row attention reconstruction for auditable Qwen2-VL cases."""

from __future__ import annotations

from typing import Any

import torch

from .data import FINANCE, VISION


class CaseAttentionTrace:
    """Record C/D-to-evidence attention without asking SDPA for full matrices.

    Hooks only observe the real hidden states, position embeddings and masks.
    They project the two target query rows and the target sequence keys, apply
    Qwen's own multimodal RoPE function, then retain per-head evidence masses
    and image-patch maps. No model tensor or output is modified.
    """

    def __init__(self, model: Any, target_company_id: str) -> None:
        self.model = model
        self.target_company_id = str(target_company_id)
        self.records: list[dict[str, Any]] = []
        self.context: tuple[Any, ...] | None = None
        self.handles = []
        layers = model.backbone.model.language_model.layers
        for layer_index, layer in enumerate(layers):
            handle = layer.self_attn.register_forward_pre_hook(
                self._hook(layer_index + 1), with_kwargs=True
            )
            self.handles.append(handle)

    def set_context(
        self,
        graph_batch: Any,
        qwen_inputs: dict[str, Any],
        company_rows: list[int],
        evidence_rows: list[int],
    ) -> None:
        self.context = (graph_batch, qwen_inputs, list(company_rows), list(evidence_rows))

    def clear_context(self) -> None:
        self.context = None

    def _hook(self, layer_number: int):
        def capture(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if self.context is None:
                return
            graph, inputs, company_rows, evidence_rows = self.context
            if self.target_company_id not in graph.company_ids:
                return
            target_graph_row = graph.company_ids.index(self.target_company_id)
            # Each bucket graph is already ordered like its sequence rows.
            batch_row = target_graph_row
            if batch_row >= len(company_rows):
                raise ValueError("bucket row map does not cover the target company")
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            position_embeddings = kwargs.get("position_embeddings")
            if hidden is None or position_embeddings is None:
                raise RuntimeError("Qwen attention hook did not receive hidden states and native RoPE embeddings")
            cpos = int(graph.company_positions[target_graph_row])
            dpos = int(graph.decision_positions[target_graph_row])
            sequence_length = hidden.shape[1]
            if not (0 <= cpos < sequence_length and 0 <= dpos < sequence_length):
                raise ValueError("target C/D positions are outside the active decoder bucket")

            # These are the actual projections used by Qwen2VLAttention.forward.
            q_hidden = hidden[batch_row, torch.tensor([cpos, dpos], device=hidden.device)]
            q = module.q_proj(q_hidden).view(1, 2, module.num_heads, module.head_dim).transpose(1, 2)
            k_hidden = hidden[batch_row : batch_row + 1]
            k = module.k_proj(k_hidden).view(
                1, sequence_length, module.num_key_value_heads, module.head_dim
            ).transpose(1, 2)
            cos, sin = position_embeddings
            query_positions = torch.tensor([cpos, dpos], device=cos.device)
            cos_q = cos[:, batch_row : batch_row + 1].index_select(2, query_positions)
            sin_q = sin[:, batch_row : batch_row + 1].index_select(2, query_positions)
            cos_k = cos[:, batch_row : batch_row + 1, :sequence_length, :]
            sin_k = sin[:, batch_row : batch_row + 1, :sequence_length, :]
            from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb

            q, _ = apply_multimodal_rotary_pos_emb(
                q, q, cos_q, sin_q, module.rope_scaling["mrope_section"]
            )
            _, k = apply_multimodal_rotary_pos_emb(
                k, k, cos_k, sin_k, module.rope_scaling["mrope_section"]
            )
            if module.num_key_value_heads != module.num_heads:
                k = k.repeat_interleave(module.num_key_value_groups, dim=1)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * float(module.scaling)

            # Qwen may use a None mask for the unpadded SDPA fast path. Reapply
            # sequence causality and the actual 2-D padding mask in that case.
            key_positions = torch.arange(sequence_length, device=hidden.device)
            query_positions = query_positions.to(hidden.device)
            scores = scores.masked_fill(
                key_positions.view(1, 1, 1, -1) > query_positions.view(1, 1, -1, 1), -torch.inf
            )
            native_mask = kwargs.get("attention_mask")
            if native_mask is not None:
                if native_mask.ndim == 4:
                    row_mask = native_mask[batch_row : batch_row + 1, :, :, :sequence_length].index_select(2, query_positions)
                    scores = scores + row_mask.float()
                elif native_mask.ndim == 2:
                    valid_keys = native_mask[batch_row, :sequence_length].bool()
                    scores = scores.masked_fill(~valid_keys.view(1, 1, 1, -1), -torch.inf)
                else:
                    raise ValueError(f"unsupported Qwen attention mask rank: {native_mask.ndim}")
            else:
                input_mask = inputs.get("attention_mask")
                if isinstance(input_mask, torch.Tensor):
                    valid_keys = input_mask[batch_row, :sequence_length].to(hidden.device).bool()
                    scores = scores.masked_fill(~valid_keys.view(1, 1, 1, -1), -torch.inf)
            weights = torch.softmax(scores, dim=-1).squeeze(0).transpose(0, 1).detach().float().cpu()
            query_positions_cpu = query_positions.detach().cpu()
            key_positions_cpu = torch.arange(sequence_length)
            future_max = 0.0
            for query_index, query_position in enumerate(query_positions_cpu.tolist()):
                future = key_positions_cpu > query_position
                if future.any():
                    future_max = max(future_max, float(weights[query_index, :, future].abs().max()))
            input_mask = inputs.get("attention_mask")
            if isinstance(input_mask, torch.Tensor):
                valid_keys_cpu = input_mask[batch_row, :sequence_length].detach().cpu().bool()
                padding_max = float(weights[:, :, ~valid_keys_cpu].abs().max()) if (~valid_keys_cpu).any() else 0.0
            else:
                padding_max = 0.0

            selected_items = [
                row for row in range(graph.num_items)
                if int(graph.item_company[row]) == target_graph_row
                and int(graph.item_modality[row]) != FINANCE
            ]
            evidence_ids = []
            evidence_mass = []
            images = {}
            for row in selected_items:
                start, end = map(int, graph.item_spans[row].tolist())
                if not 0 <= start < end <= sequence_length:
                    raise ValueError(f"evidence span {(start, end)} is outside the traced sequence")
                evidence_id = graph.evidence_ids[row] if graph.evidence_ids else str(row)
                evidence_ids.append(evidence_id)
                evidence_mass.append(weights[:, :, start:end].sum(dim=-1))
                if int(graph.item_modality[row]) != VISION:
                    continue
                image_patch = weights[:, :, start:end]
                image_index = int(graph.image_indices[row])
                grid = inputs.get("image_grid_thw")
                if grid is None or image_index < 0 or image_index >= len(grid):
                    raise ValueError("vision evidence is missing its native image_grid_thw mapping")
                temporal, height, width = map(int, grid[image_index].tolist())
                merge = int(self.model.backbone.config.vision_config.spatial_merge_size)
                expected = temporal * height * width // (merge * merge)
                if image_patch.shape[-1] != expected:
                    raise ValueError(
                        f"visual attention has {image_patch.shape[-1]} tokens but Qwen grid expects {expected}"
                    )
                images[evidence_id] = {
                    "attention": image_patch.reshape(2, module.num_heads, temporal, height // merge, width // merge),
                    "grid_thw": [temporal, height, width],
                    "merge_size": merge,
                    "evidence_row": row,
                }
            self.records.append({
                "layer": layer_number,
                "target_company_id": self.target_company_id,
                "query_names": ["C", "D"],
                "heads": int(module.num_heads),
                "target_batch_row": batch_row,
                "target_graph_row": target_graph_row,
                "target_global_row": company_rows[batch_row],
                "head_marker_attention": weights[:, :, [cpos, dpos]],
                "head_decision_to_company_marker_mass": weights[1, :, cpos],
                "evidence_ids": evidence_ids,
                "head_evidence_mass": torch.stack(evidence_mass, dim=-1) if evidence_mass else torch.zeros(2, module.num_heads, 0),
                "head_visual_attention": images,
                "future_token_max_weight": future_max,
                "padding_token_max_weight": padding_max,
                "attention_masked_future_and_padding": future_max == 0.0 and padding_max == 0.0,
            })
        return capture

    def close(self) -> None:
        self.clear_context()
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
