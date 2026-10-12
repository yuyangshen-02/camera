"""Length buckets for native encoding; graph message passing remains global."""

from dataclasses import replace
from typing import Any

import torch

from .data import VISION, GraphBatch, incoming_k_hop_subgraph


def length_buckets(lengths: list[int], token_budget: int, max_rows: int = 64) -> list[list[int]]:
    if token_budget < 1 or max_rows < 1 or not lengths or min(lengths) < 1:
        raise ValueError("length bucket budgets and sequence lengths must be positive")
    if max(lengths) > token_budget:
        raise ValueError("one complete company sequence exceeds the chunk token budget")
    buckets, current = [], []
    for row in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        if current and (len(current) >= max_rows or (len(current) + 1) * lengths[current[0]] > token_budget):
            buckets.append(sorted(current))
            current = []
        current.append(row)
    if current:
        buckets.append(sorted(current))
    return buckets


def chunk_inputs(batch: GraphBatch, inputs: dict[str, torch.Tensor], lengths: list[int],
                 token_budget: int) -> list[dict[str, Any]]:
    """Slice processor tensors without dropping companies, evidence or images."""
    supported = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
    if set(inputs) - supported:
        raise ValueError(f"unsupported processor tensors for length buckets: {sorted(set(inputs) - supported)}")
    probe = replace(batch, train_mask=torch.ones_like(batch.train_mask),
                    val_mask=torch.zeros_like(batch.val_mask), test_mask=torch.zeros_like(batch.test_mask))
    grid = inputs.get("image_grid_thw")
    offsets = [0]
    if grid is not None:
        for count in grid.prod(dim=1).tolist():
            offsets.append(offsets[-1] + int(count))
        if "pixel_values" not in inputs or offsets[-1] != inputs["pixel_values"].shape[0]:
            raise ValueError("processor image grids must match flattened image patches")
    chunks = []
    for rows in length_buckets(lengths, token_budget):
        graph, _ = incoming_k_hop_subgraph(probe, rows, 0, "train")
        evidence_rows = torch.nonzero(torch.isin(batch.item_company, torch.tensor(rows, device=batch.item_company.device)),
                                     as_tuple=False).flatten()
        width = max(lengths[row] for row in rows)
        local = {key: inputs[key][rows, :width].contiguous() for key in ("input_ids", "attention_mask")}
        # Processor images follow company/sequence occurrence order, which can
        # differ from the global evidence-table order. Preserve that ordering
        # for Qwen's image placeholders and its multimodal RoPE calculation.
        image_ids = sorted(int(batch.image_indices[row]) for row in evidence_rows.tolist()
                           if int(batch.item_modality[row]) == VISION)
        if image_ids:
            if grid is None or min(image_ids) < 0:
                raise ValueError("image evidence requires valid processor image indices")
            local["image_grid_thw"] = grid[image_ids].contiguous()
            local["pixel_values"] = torch.cat([inputs["pixel_values"][offsets[i]:offsets[i+1]] for i in image_ids])
            # incoming_k_hop_subgraph already maps sorted original image IDs to
            # the corresponding local indices, including non-monotonic rows.
        chunks.append({"graph": graph, "company_rows": rows, "evidence_rows": evidence_rows.tolist(), "inputs": local})
    return chunks
