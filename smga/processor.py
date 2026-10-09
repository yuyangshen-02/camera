"""Build Qwen sequences and evidence spans from prepared source payloads."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from .data import FINANCE, TEXT, VISION, GraphBatch
from .batching import chunk_inputs
from .qwen import validate_marker_tokens, validate_sequence_layout, validate_marker_positions


COMPANY_MARKER = "<|object_ref_start|>"
DECISION_MARKER = "<|object_ref_end|>"
EVIDENCE_BEGIN = "<|box_start|>"
EVIDENCE_END = "<|box_end|>"


class EvidenceProcessor:
    """Label-free processor callback for one independent sequence per company.

    The source preparer fixes retained evidence. This callback never drops rows,
    samples neighbors, truncates processor output, or reads outcome labels.
    """

    def __init__(self, processor: Any, max_sequence_tokens: int = 2048, max_batch_tokens: int = 65536,
                 chunk_token_budget: int | None = None):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.tokenizer.padding_side = "right"
        self.marker_token_ids = validate_marker_tokens(self.tokenizer, COMPANY_MARKER, DECISION_MARKER)
        self.evidence_token_ids = validate_marker_tokens(self.tokenizer, EVIDENCE_BEGIN, EVIDENCE_END)
        self.max_sequence_tokens = max_sequence_tokens
        self.max_batch_tokens = max_batch_tokens
        self.chunk_token_budget = chunk_token_budget

    def __call__(self, batch: GraphBatch) -> dict[str, Any]:
        if batch.evidence_content is None or batch.evidence_ids is None:
            raise ValueError("prepared data must retain evidence IDs and raw payloads")
        texts, images = [], []
        evidence_rows_by_company = [[] for _ in batch.company_ids]
        image_rows = []
        spans = batch.item_spans.clone()
        image_indices = torch.full_like(batch.image_indices, -1)
        company_positions = torch.empty(batch.num_companies, dtype=torch.long, device=spans.device)
        decision_positions = torch.empty_like(company_positions)
        rows_by_company = [[] for _ in batch.company_ids]
        for row, owner in enumerate(batch.item_company.tolist()):
            rows_by_company[int(owner)].append(row)
        try:
            for owner, company in enumerate(batch.company_ids):
                content: list[dict[str, Any]] = [{"type": "text", "text": f"Company ID: {company}. Assess corporate risk from the supplied evidence.\n"}]
                for row in rows_by_company[owner]:
                    modality = int(batch.item_modality[row])
                    if modality == FINANCE:
                        spans[row] = torch.tensor([-1, -1], device=spans.device)
                        continue
                    evidence_rows_by_company[owner].append(row)
                    content.append({"type": "text", "text": EVIDENCE_BEGIN})
                    payload = batch.evidence_content[row] or {}
                    if modality == TEXT:
                        text = payload.get("text", payload.get("content"))
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError(f"text payload missing for {batch.evidence_ids[row]}")
                        for marker in [EVIDENCE_BEGIN, EVIDENCE_END, COMPANY_MARKER, DECISION_MARKER]:
                            text = text.replace(marker, marker.replace("<", "&lt;"))
                        content.append({"type": "text", "text": text})
                    elif modality == VISION:
                        path = payload.get("image_path")
                        if not path:
                            raise ValueError(f"local image_path missing for {batch.evidence_ids[row]}")
                        with Image.open(path) as source:
                            image = source.convert("RGB")
                        images.append(image)
                        image_rows.append(row)
                        image_indices[row] = len(images) - 1
                        content.append({"type": "image", "image": str(path)})
                    else:
                        raise ValueError("unsupported evidence modality")
                    content.append({"type": "text", "text": EVIDENCE_END})
                # Adjacent existing vocabulary markers; no new tokenizer entries.
                content.append({"type": "text", "text": COMPANY_MARKER + DECISION_MARKER})
                texts.append(self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=False))
            inputs = self.processor(text=texts, images=images or None, padding=True, return_tensors="pt")
        finally:
            for image in images:
                image.close()
        ids = inputs["input_ids"].tolist()
        masks = inputs["attention_mask"]
        lengths = masks.sum(dim=1).tolist()
        if max(lengths) > self.max_sequence_tokens:
            raise ValueError(f"sequence budget exceeded: max={max(lengths)}, budget={self.max_sequence_tokens}; reduce fixed evidence budgets during preparation")
        padded_tokens = int(inputs["input_ids"].numel())
        company_id, decision_id = self.marker_token_ids
        image_pad = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        begin_id, end_id = self.evidence_token_ids
        for owner, sequence in enumerate(ids):
            positions = [i for i in range(len(sequence) - 1) if sequence[i:i + 2] == [company_id, decision_id]]
            if len(positions) != 1:
                raise ValueError("company/decision marker pair must occur exactly once per company")
            company_positions[owner] = positions[0]
            decision_positions[owner] = positions[0] + 1
            starts = [i for i, token in enumerate(sequence) if token == begin_id]
            stops = [i for i, token in enumerate(sequence) if token == end_id]
            if len(starts) != len(evidence_rows_by_company[owner]) or len(stops) != len(starts):
                raise ValueError("evidence boundary markers do not match retained source rows")
            for row, start_marker, stop in zip(evidence_rows_by_company[owner], starts, stops):
                start = start_marker + 1
                if int(batch.item_modality[row]) == VISION:
                    locations = [i for i in range(start, stop) if sequence[i] == image_pad]
                    if not locations or locations != list(range(locations[0], locations[-1] + 1)):
                        raise ValueError("image evidence must map to one contiguous expanded visual-token span")
                    start, stop = locations[0], locations[-1] + 1
                if stop <= start:
                    raise ValueError("empty evidence token span")
                spans[row, 0], spans[row, 1] = start, stop
        if image_rows:
            merge = int(self.processor.image_processor.merge_size)
            grid_lengths = (inputs["image_grid_thw"].prod(dim=1) // (merge * merge)).tolist()
            if len(grid_lengths) != len(image_rows):
                raise ValueError("image grid count differs from source image count")
            for row, expected in zip(image_rows, grid_lengths):
                if int(spans[row, 1] - spans[row, 0]) != int(expected):
                    raise ValueError("expanded image-token span differs from Qwen visual merger length")
        # Update the supplied graph object before QwenSMGA checks its contract.
        batch.item_spans = spans
        batch.image_indices = image_indices
        batch.company_positions = company_positions
        batch.decision_positions = decision_positions
        validate_sequence_layout(batch, inputs["input_ids"])
        validate_marker_positions(batch, inputs["input_ids"], self.marker_token_ids)
        chunks = None
        if self.chunk_token_budget is not None and padded_tokens > self.chunk_token_budget:
            chunks = chunk_inputs(batch, dict(inputs), lengths, self.chunk_token_budget)
        processed_tokens = sum(int(c["inputs"]["input_ids"].numel()) for c in chunks) if chunks else padded_tokens
        if processed_tokens > self.max_batch_tokens:
            raise ValueError(f"exact neighborhood exceeds token budget: companies={batch.num_companies}, padded_tokens={processed_tokens}, budget={self.max_batch_tokens}")
        self.last_batch_stats = {"companies": batch.num_companies, "evidence": batch.num_items,
                                 "images": len(image_rows), "sequence_lengths": lengths,
                                 "padded_tokens": processed_tokens, "unbucketed_padded_tokens": padded_tokens,
                                 "chunk_count": len(chunks) if chunks else 1}
        if chunks:
            return {"qwen_chunks": chunks}
        return dict(inputs)
