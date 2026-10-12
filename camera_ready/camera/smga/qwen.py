"""Optional Qwen2-VL insertion bridge (Transformers 4.57.1)."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
from typing import Any, Iterator

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .adapter import AdapterOutput, SMGAAdapter, SMGAConfig
from .data import FINANCE, TEXT, VISION, GraphBatch


class _PrefixComplete(Exception):
    """Internal early return after the frozen decoder prefix."""


def validate_marker_tokens(tokenizer: Any, company_marker: str, decision_marker: str) -> tuple[int, int]:
    """Resolve two distinct, already-vocabulary marker tokens without resizing embeddings."""
    vocab = tokenizer.get_vocab()
    token_ids = []
    for marker in (company_marker, decision_marker):
        if marker not in vocab:
            raise ValueError(f"marker {marker!r} is not in the checkpoint vocabulary; do not add tokens to a frozen model")
        token_id = int(vocab[marker])
        if tokenizer.convert_ids_to_tokens(token_id) != marker:
            raise ValueError(f"marker {marker!r} does not round-trip to a single tokenizer token")
        token_ids.append(token_id)
    if token_ids[0] == token_ids[1]:
        raise ValueError("company and decision markers must use distinct token IDs")
    return token_ids[0], token_ids[1]


def validate_sequence_layout(batch: GraphBatch, input_ids: torch.Tensor) -> None:
    """Enforce the label-free evidence prefix and adjacent C/D marker contract."""
    if input_ids.ndim != 2 or input_ids.shape[0] != batch.num_companies:
        raise ValueError("input_ids must contain one padded sequence per graph company")
    if batch.company_positions is None or batch.decision_positions is None:
        raise ValueError("company_positions and decision_positions are required")
    company = batch.company_positions.to(input_ids.device, dtype=torch.long)
    decision = batch.decision_positions.to(input_ids.device, dtype=torch.long)
    if (company < 0).any() or (decision != company + 1).any() or (decision >= input_ids.shape[1]).any():
        raise ValueError("each decision marker must immediately follow an in-range company marker")
    modalities = batch.item_modality.to(input_ids.device)
    owners = batch.item_company.to(input_ids.device)
    spans = batch.item_spans.to(input_ids.device)
    financial = modalities == FINANCE
    if financial.any() and not torch.all(spans[financial] == -1):
        raise ValueError("financial evidence must not claim decoder token spans")
    for row in torch.nonzero(~financial, as_tuple=False).flatten().tolist():
        start, end = map(int, spans[row].tolist())
        owner = int(owners[row])
        if not (0 <= start < end <= int(company[owner])):
            raise ValueError(f"evidence token span {(start, end)} must precede its company's marker")


def validate_marker_positions(
    batch: GraphBatch, input_ids: torch.Tensor, marker_token_ids: tuple[int, int]
) -> None:
    company_id, decision_id = marker_token_ids
    rows = torch.arange(batch.num_companies, device=input_ids.device)
    positions = batch.company_positions.to(input_ids.device)
    decisions = batch.decision_positions.to(input_ids.device)
    if not torch.all(input_ids[rows, positions] == company_id) or not torch.all(
        input_ids[rows, decisions] == decision_id
    ):
        raise ValueError("processor sequences do not contain the bound company/decision marker IDs at saved positions")


def _slice_decoder_kwargs(kwargs: dict[str, Any], row: int, batch_size: int) -> dict[str, Any]:
    """Keep the native decoder masks and multimodal positions for one company."""
    def select(value: Any, key: str) -> Any:
        if isinstance(value, torch.Tensor):
            if key == "position_ids" and value.ndim == 3 and value.shape[1] == batch_size:
                return value[:, row : row + 1].detach()
            if key == "position_embeddings" and value.ndim == 4 and value.shape[1] == batch_size:
                return value[:, row : row + 1].detach()
            if value.ndim >= 1 and value.shape[0] == batch_size:
                return value[row : row + 1].detach()
            return value.detach()
        if isinstance(value, tuple):
            return tuple(select(item, key) for item in value)
        if isinstance(value, list):
            return [select(item, key) for item in value]
        return value

    return {key: select(value, key) for key, value in kwargs.items()}


def _repeat_decoder_kwargs(kwargs: dict[str, Any], batch_size: int) -> dict[str, Any]:
    """Repeat one sequence's native mask and RoPE tensors to preserve its bucket shape."""
    def repeat(value: Any, key: str) -> Any:
        if isinstance(value, torch.Tensor):
            if key == "position_ids" and value.ndim == 3 and value.shape[1] == 1:
                return value.repeat(1, batch_size, 1)
            if key == "position_embeddings" and value.ndim == 4 and value.shape[1] == 1:
                return value.repeat(1, batch_size, 1, 1)
            if value.ndim >= 1 and value.shape[0] == 1:
                return value.repeat(batch_size, *([1] * (value.ndim - 1)))
            return value
        if isinstance(value, tuple):
            return tuple(repeat(item, key) for item in value)
        if isinstance(value, list):
            return [repeat(item, key) for item in value]
        return value

    return {key: repeat(value, key) for key, value in kwargs.items()}


def _tensor_sha256(value: torch.Tensor) -> str:
    raw = value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _case_image_hashes(inputs: dict[str, Any], graph: GraphBatch, target_row: int) -> list[str]:
    grid, pixels = inputs.get("image_grid_thw"), inputs.get("pixel_values")
    if grid is None or pixels is None:
        return []
    image_rows = torch.nonzero(
        (graph.item_company == target_row) & (graph.item_modality == VISION), as_tuple=False
    ).flatten()
    image_ids = sorted(set(int(index) for index in graph.image_indices[image_rows].tolist()))
    offsets = [0]
    for count in grid.prod(dim=1).tolist():
        offsets.append(offsets[-1] + int(count))
    if offsets[-1] != pixels.shape[0]:
        raise ValueError("Qwen pixel_values do not match image_grid_thw during case capture")
    return [
        _tensor_sha256(pixels[offsets[index] : offsets[index + 1]])
        for index in image_ids
    ]


class QwenSMGA(nn.Module):
    """Frozen Qwen2-VL with graph adapters after selected decoder layers.

    `qwen_inputs` is the mapping returned by the checkpoint's AutoProcessor;
    `graph_batch` rows and token spans must use the same per-company ordering.
    Image placeholders must already be expanded by the processor into merged
    visual token spans. Marker positions are passed explicitly in GraphBatch.
    """

    def __init__(
        self,
        backbone: nn.Module,
        adapter: SMGAAdapter,
        insert_layers: list[int],
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        layer_count = len(backbone.model.language_model.layers)
        if not insert_layers or sorted(set(insert_layers)) != insert_layers:
            raise ValueError("insert_layers must be a non-empty sorted list of unique 1-based layer numbers")
        if any(layer_number < 1 or layer_number >= layer_count for layer_number in insert_layers):
            raise ValueError("each insertion layer must leave at least one native decoder layer afterward")
        if len(insert_layers) != adapter.config.num_insertions:
            raise ValueError("SMGAConfig.num_insertions must equal the number of Qwen insertion layers")
        native_hidden = backbone.model.language_model.layers[0].self_attn.q_proj.in_features
        if adapter.config.hidden_size != native_hidden:
            raise ValueError(
                f"SMGA hidden_size {adapter.config.hidden_size} does not match Qwen decoder width {native_hidden}"
            )
        self.backbone = backbone
        self.adapter = adapter
        # This wrapper classifies the final decision-marker state with its own
        # head; SMGAAdapter.classifier is only for graph-only experiments.
        for parameter in self.adapter.classifier.parameters():
            parameter.requires_grad_(False)
        self.insert_layers = insert_layers
        self.gradient_checkpointing = gradient_checkpointing
        if gradient_checkpointing:
            enable = getattr(backbone, "gradient_checkpointing_enable", None)
            if not callable(enable):
                raise ValueError("this Qwen backbone does not expose gradient_checkpointing_enable()")
            enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.classifier = nn.Linear(adapter.config.hidden_size, adapter.config.num_classes)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()
        self._active_batch: GraphBatch | None = None
        self._checkpoint_batch: GraphBatch | None = None
        self._active_graph_outputs: list[AdapterOutput] = []
        self._visual_features: torch.Tensor | None = None
        self._input_embeddings: torch.Tensor | None = None
        self._prefix_capture: dict[str, Any] | None = None
        self._case_edge_mask: torch.Tensor | None = None
        self._case_trace_gnn = False
        self._case_gnn_trace: dict[str, Any] = {}
        self._case_graph_state_override: torch.Tensor | None = None
        self._case_capture: dict[str, Any] | None = None
        self._case_attention_trace: Any | None = None
        self._current_qwen_inputs: dict[str, Any] | None = None
        self.backbone_identifier = getattr(getattr(backbone, "config", None), "_name_or_path", None)
        self.marker_token_ids: tuple[int, int] | None = None
        self._handles = []

        text_model = self.backbone.model.language_model
        layers = text_model.layers
        devices = {layer.self_attn.q_proj.weight.device for layer in layers}
        devices.add(self.backbone.model.get_input_embeddings().weight.device)
        devices.add(self.backbone.model.visual.patch_embed.proj.weight.device)
        if len(devices) != 1:
            raise ValueError("this Qwen bridge requires the vision tower and all decoder layers on one device")
        first_device = layers[insert_layers[0] - 1].self_attn.q_proj.weight.device
        self.adapter.to(first_device)
        self.classifier.to(first_device)
        for layer_number in insert_layers:
            insertion_index = len(self._handles)
            handle = layers[layer_number - 1].register_forward_hook(
                self._decoder_hook(insertion_index), with_kwargs=True
            )
            self._handles.append(handle)
        visual = self.backbone.model.visual
        self._visual_handle = visual.merger.register_forward_hook(self._capture_visual)
        self._handles.append(self._visual_handle)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        config: SMGAConfig,
        insert_layers: list[int] | None = None,
        dtype: str = "bfloat16",
        device_map: str | dict[str, Any] | None = None,
        local_files_only: bool = True,
        gradient_checkpointing: bool = False,
    ) -> "QwenSMGA":
        try:
            from transformers import Qwen2VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError("install SMGA with the optional Qwen dependencies: pip install -e '.[qwen]'") from exc
        torch_dtype = getattr(torch, dtype, None)
        if not isinstance(torch_dtype, torch.dtype):
            raise ValueError(f"unsupported torch dtype {dtype!r}")
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=torch_dtype,
            device_map=device_map or ("auto" if torch.cuda.is_available() else None),
            local_files_only=local_files_only,
            low_cpu_mem_usage=True,
        )
        return cls(model, SMGAAdapter(config), insert_layers or [14], gradient_checkpointing)

    def _capture_visual(self, _module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        self._visual_features = output

    def _capture_target_visual_features(self, batch: GraphBatch, target_row: int) -> None:
        if self._case_capture is None or self._visual_features is None or self._current_image_grid_thw is None:
            return
        item_rows = torch.nonzero(
            (batch.item_company == target_row) & (batch.item_modality == VISION), as_tuple=False
        ).flatten().tolist()
        if not item_rows:
            self._case_capture["target_image_features"] = self._visual_features.new_zeros(
                (0, self._visual_features.shape[-1])
            )
            return
        grid = self._current_image_grid_thw
        merge = int(self.backbone.config.vision_config.spatial_merge_size)
        lengths = (grid[:, 0] * grid[:, 1] * grid[:, 2] // (merge * merge)).tolist()
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + int(length))
        if offsets[-1] != self._visual_features.shape[0]:
            raise ValueError("cached target image features do not match native image_grid_thw lengths")
        image_rows = sorted((int(batch.image_indices[row]), row) for row in item_rows)
        if any(image_id < 0 or image_id >= len(lengths) for image_id, _ in image_rows):
            raise ValueError("target image index is outside the current Qwen visual batch")
        pieces = [self._visual_features[offsets[index] : offsets[index + 1]] for index, _ in image_rows]
        self._case_capture["target_image_features"] = torch.cat(pieces, dim=0).detach()

    @staticmethod
    def _needs_early_features(batch: GraphBatch) -> bool:
        nonfinancial = batch.item_modality != FINANCE
        if not nonfinancial.any():
            return False
        if batch.early_feature_mask is None:
            return batch.early_features is None
        return bool((nonfinancial & ~batch.early_feature_mask.to(nonfinancial.device)).any())

    def bind_marker_tokens(self, tokenizer: Any, company_marker: str, decision_marker: str) -> tuple[int, int]:
        """Validate fixed checkpoint tokens and enforce them at saved positions."""
        return self.set_marker_token_ids(validate_marker_tokens(tokenizer, company_marker, decision_marker))

    def set_marker_token_ids(self, marker_token_ids: tuple[int, int]) -> tuple[int, int]:
        if len(marker_token_ids) != 2 or min(marker_token_ids) < 0 or marker_token_ids[0] == marker_token_ids[1]:
            raise ValueError("company and decision marker IDs must be distinct non-negative integers")
        self.marker_token_ids = tuple(map(int, marker_token_ids))
        return self.marker_token_ids

    def _prepare_early_features(
        self,
        batch: GraphBatch,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor | None,
    ) -> None:
        embeds = self._input_embeddings
        if embeds is None:
            raise RuntimeError("input token embeddings were not captured")
        modalities_cpu_or_device = batch.item_modality
        nonfinancial = modalities_cpu_or_device != FINANCE
        if batch.early_feature_mask is not None:
            needs_read = nonfinancial & ~batch.early_feature_mask.to(nonfinancial.device)
        else:
            needs_read = nonfinancial if batch.early_features is None else torch.zeros_like(nonfinancial)
        if not needs_read.any():
            return
        vision_rows = torch.nonzero((batch.item_modality == VISION) & needs_read, as_tuple=False).flatten()
        if vision_rows.numel() and (self._visual_features is None or image_grid_thw is None):
            raise ValueError("image evidence needs pixel_values and image_grid_thw from the Qwen processor")
        if batch.early_features is not None:
            if batch.early_features.shape[-1] != embeds.shape[-1]:
                raise ValueError("precomputed early_features must use the Qwen hidden width")
            early = batch.early_features.to(device=embeds.device, dtype=embeds.dtype).clone()
        else:
            early = embeds.new_zeros(batch.num_items, embeds.shape[-1])
        if batch.early_feature_mask is None:
            feature_mask = torch.zeros(batch.num_items, dtype=torch.bool, device=embeds.device)
        else:
            feature_mask = batch.early_feature_mask.to(embeds.device, dtype=torch.bool).clone()
        spans = batch.item_spans.to(embeds.device)
        companies = batch.item_company.to(embeds.device)
        modalities = batch.item_modality.to(embeds.device)
        image_segments: dict[int, tuple[int, int]] = {}
        visual_features = self._visual_features
        if visual_features is not None and image_grid_thw is not None:
            merge = int(self.backbone.config.vision_config.spatial_merge_size)
            lengths = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2] // (merge * merge)).tolist()
            offset = 0
            for image_index, length in enumerate(lengths):
                image_segments[image_index] = (offset, offset + int(length))
                offset += int(length)
            if offset != visual_features.shape[0]:
                raise ValueError("Qwen visual merger output does not match image_grid_thw token counts")
        for row in range(batch.num_items):
            if not bool(needs_read[row]):
                continue
            modality = int(modalities[row])
            if modality == FINANCE:
                continue
            start, end = map(int, spans[row].tolist())
            company = int(companies[row])
            if not 0 <= company < embeds.shape[0] or not 0 <= start < end <= embeds.shape[1]:
                raise ValueError(f"invalid early-feature token span {(company, start, end)}")
            if modality == TEXT:
                early[row] = embeds[company, start:end].mean(0)
            elif modality == VISION:
                image_index = int(batch.image_indices[row])
                if image_index not in image_segments:
                    raise ValueError(f"no visual-token offset for image index {image_index}")
                image_start, image_end = image_segments[image_index]
                early[row] = visual_features[image_start:image_end].mean(0).to(early.dtype)
        feature_mask |= nonfinancial.to(feature_mask.device)
        batch.early_features = early
        batch.early_feature_mask = feature_mask

    def _decoder_hook(self, insertion_index: int):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
            batch = self._active_batch or self._checkpoint_batch
            if batch is None:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[0] != batch.num_companies:
                raise ValueError("decoder rows must align one-to-one with GraphBatch.company_ids")
            if insertion_index == 0 and self._case_graph_state_override is None:
                # Text early states are readily available. Vision vectors are
                # supplied as processor-pooled `early_features` in the public interface.
                if self._needs_early_features(batch):
                    if self._input_embeddings is None:
                        raise RuntimeError("Qwen token embeddings were not captured")
                    self._prepare_early_features(batch, self._current_input_ids, self._current_image_grid_thw)
            if self._prefix_capture is not None:
                self._prefix_capture["hidden"] = hidden.detach()
                self._prefix_capture["kwargs"] = dict(kwargs)
                if self._case_capture is not None and self._case_capture["target_company_id"] in batch.company_ids:
                    target_row = batch.company_ids.index(self._case_capture["target_company_id"])
                    self._capture_target_visual_features(batch, target_row)
                raise _PrefixComplete
            if self._case_capture is not None and insertion_index == 0:
                pooled = hidden.new_zeros(batch.num_items, hidden.shape[-1])
                for evidence_row in range(batch.num_items):
                    if int(batch.item_modality[evidence_row]) == FINANCE:
                        continue
                    start, end = map(int, batch.item_spans[evidence_row].tolist())
                    owner = int(batch.item_company[evidence_row])
                    pooled[evidence_row] = hidden[owner, start:end].mean(0)
                target_id = self._case_capture["target_company_id"]
                if target_id in batch.company_ids:
                    target_row = batch.company_ids.index(target_id)
                    self._capture_target_visual_features(batch, target_row)
                    self._case_capture.update(
                        pooled_hidden=pooled.detach(),
                        target_prefix_hidden=hidden[target_row : target_row + 1].detach(),
                        target_layer_kwargs=_slice_decoder_kwargs(kwargs, target_row, batch.num_companies),
                        target_company_position=batch.company_positions[target_row : target_row + 1].detach(),
                        target_decision_position=batch.decision_positions[target_row : target_row + 1].detach(),
                    )
                    position_embeddings = self._case_capture["target_layer_kwargs"].get("position_embeddings")
                    if position_embeddings is not None:
                        position_end = int(batch.decision_positions[target_row]) + 1
                        self._case_capture["target_rope_prefix_sha256"] = [
                            _tensor_sha256(part[..., :position_end, :]) for part in position_embeddings
                        ]
                    if self._current_qwen_inputs is not None:
                        current = self._current_qwen_inputs
                        self._case_capture.update(
                            target_input_ids=current["input_ids"][target_row].detach(),
                            target_attention_mask=current["attention_mask"][target_row].detach(),
                        )
                        grid = current.get("image_grid_thw")
                        image_rows = torch.nonzero(
                            (batch.item_company == target_row) & (batch.item_modality == VISION),
                            as_tuple=False,
                        ).flatten()
                        if grid is not None and image_rows.numel():
                            image_ids = batch.image_indices[image_rows].to(grid.device, dtype=torch.long)
                            self._case_capture["target_image_grid_thw"] = grid.index_select(0, image_ids).detach()
                        self._case_capture["target_image_pixel_sha256"] = _case_image_hashes(
                            current, batch, target_row
                        )
            if self._case_graph_state_override is not None:
                states = self._case_graph_state_override.to(device=hidden.device, dtype=hidden.dtype)
                if states.shape != (batch.num_companies, self.adapter.config.graph_width):
                    raise ValueError("cached graph states must have one graph-width row per sequence")
                result = AdapterOutput(
                    states,
                    hidden.new_zeros((0, self.adapter.config.graph_width)),
                    hidden.new_zeros((0, self.adapter.config.graph_width)),
                    hidden.new_zeros(()),
                )
            else:
                gnn_trace = {} if self._case_trace_gnn else None
                result = self.adapter(
                    batch,
                    layer_hidden=hidden,
                    insertion_index=insertion_index,
                    edge_mask=self._case_edge_mask,
                    trace=gnn_trace,
                )
                if gnn_trace is not None:
                    self._case_gnn_trace.update(gnn_trace)
            positions = batch.company_positions
            if positions is None:
                raise ValueError("company_positions are required for graph write-back")
            hidden = self.adapter.write_back(hidden, positions, result.company_states, insertion_index)
            self._active_graph_outputs.append(result)
            if isinstance(output, tuple):
                return (hidden, *output[1:])
            return hidden

        return hook

    @contextmanager
    def _call_context(self, batch: GraphBatch, input_ids: torch.Tensor) -> Iterator[None]:
        if self._active_batch is not None:
            raise RuntimeError("QwenSMGA does not allow re-entrant calls on the same model instance")
        self._active_batch = batch
        self._active_graph_outputs = []
        self._visual_features = None
        self._current_input_ids = input_ids
        self._current_image_grid_thw = None
        try:
            yield
        finally:
            self._active_batch = None
            self._current_input_ids = None
            self._current_image_grid_thw = None

    def forward(
        self,
        graph_batch: GraphBatch,
        *,
        edge_mask: torch.Tensor | None = None,
        trace_gnn: bool = False,
        attention_trace: Any | None = None,
        capture_case: bool = False,
        case_target_id: str | None = None,
        graph_state_override: torch.Tensor | None = None,
        use_cache: bool = False,
        **qwen_inputs: Any,
    ) -> dict[str, Any]:
        if edge_mask is not None and (edge_mask.shape != (graph_batch.edge_index.shape[0],)
                                      or not torch.isfinite(edge_mask).all()
                                      or ((edge_mask != 0) & (edge_mask != 1)).any()):
            raise ValueError("edge_mask must contain one finite binary message mask per graph edge")
        if capture_case and not case_target_id:
            raise ValueError("case_target_id is required when capturing counterfactual forward state")
        self._case_edge_mask = edge_mask
        self._case_trace_gnn = trace_gnn
        self._case_gnn_trace = {}
        self._case_graph_state_override = graph_state_override
        self._case_capture = ({"target_company_id": case_target_id} if capture_case else None)
        self._case_attention_trace = attention_trace
        if "qwen_chunks" in qwen_inputs:
            if len(qwen_inputs) != 1:
                raise ValueError("qwen_chunks cannot be mixed with unbucketed processor inputs")
            try:
                if use_cache:
                    raise ValueError("cached generation requires one unbucketed company sequence")
                return self._forward_chunks(
                    graph_batch,
                    qwen_inputs["qwen_chunks"],
                    edge_mask=edge_mask,
                    trace_gnn=trace_gnn,
                    attention_trace=attention_trace,
                    capture_case=capture_case,
                )
            finally:
                self._case_edge_mask = None
                self._case_graph_state_override = None
                self._case_capture = None
                self._case_attention_trace = None
        if "input_ids" not in qwen_inputs:
            raise ValueError("Qwen processor inputs must include input_ids")
        text_model = self.backbone.model.language_model
        input_device = text_model.layers[self.insert_layers[0] - 1].self_attn.q_proj.weight.device
        qwen_inputs = {
            key: value.to(input_device) if isinstance(value, torch.Tensor) else value
            for key, value in qwen_inputs.items()
        }
        input_ids = qwen_inputs["input_ids"]
        validate_sequence_layout(graph_batch, input_ids)
        if self.marker_token_ids is not None:
            validate_marker_positions(graph_batch, input_ids, self.marker_token_ids)
        graph_batch = graph_batch.to(input_device)
        self._checkpoint_batch = graph_batch if self.training and self.gradient_checkpointing else None
        self._input_embeddings = self.backbone.model.get_input_embeddings()(input_ids)
        self._current_qwen_inputs = qwen_inputs
        try:
            if attention_trace is not None:
                attention_trace.set_context(graph_batch, qwen_inputs, list(range(graph_batch.num_companies)),
                                            list(range(graph_batch.num_items)))
            with self._call_context(graph_batch, input_ids):
                self._current_image_grid_thw = qwen_inputs.get("image_grid_thw")
                outputs = self.backbone.model(
                    **qwen_inputs,
                    output_hidden_states=False,
                    return_dict=True,
                    use_cache=use_cache,
                )
        finally:
            if attention_trace is not None:
                attention_trace.clear_context()
            # These tensors retain full prompt and image activations; release them
            # immediately after one forward to keep 7B training memory bounded.
            self._input_embeddings = None
            self._visual_features = None
            self._current_qwen_inputs = None
        if not self._active_graph_outputs:
            raise RuntimeError("no graph insertion hook ran")
        layer_devices = {
            layer.self_attn.q_proj.weight.device for layer in self.backbone.model.language_model.layers
        }
        if len(layer_devices) != 1 or next(iter(layer_devices)) != self.adapter.layer_down[0].weight.device:
            raise RuntimeError("Qwen graph insertion layers must share one device in this implementation")
        final_hidden = outputs.last_hidden_state
        rows = torch.arange(graph_batch.num_companies, device=final_hidden.device)
        decision = final_hidden[rows, graph_batch.decision_positions.to(final_hidden.device)]
        logits = self.classifier(decision.to(self.classifier.weight.dtype))
        result = {
            "logits": logits,
            "alignment_loss": torch.stack([item.alignment_loss for item in self._active_graph_outputs]).mean(),
            "graph_outputs": self._active_graph_outputs,
            "backbone_identifier": self.backbone_identifier,
        }
        if self.adapter.config.prediction_task == "regression":
            result["predictions"] = logits.float().squeeze(-1)
        else:
            result["probabilities"] = torch.softmax(logits.float(), dim=-1)
        if trace_gnn:
            result["gnn_trace"] = self._case_gnn_trace
        if capture_case:
            self._case_capture.update(graph_batch=graph_batch, company_ids=list(graph_batch.company_ids))
            if "pooled_hidden" not in self._case_capture:
                raise RuntimeError("the target did not pass the graph insertion layer")
            target_row = graph_batch.company_ids.index(case_target_id)
            self._case_capture["unmasked_graph_state"] = self._active_graph_outputs[0].company_states[target_row].detach()
            self._case_capture["target_bucket"] = {
                "graph": graph_batch,
                "inputs": qwen_inputs,
                "target_local_row": target_row,
                "batch_size": graph_batch.num_companies,
            }
            result["case_cache"] = self._case_capture
        if use_cache:
            result["past_key_values"] = outputs.past_key_values
            result["generation_logits"] = self.backbone.lm_head(final_hidden[:, -1:, :])
        return result

    def _forward_chunks(
        self,
        graph_batch: GraphBatch,
        chunks: list[dict[str, Any]],
        *,
        edge_mask: torch.Tensor | None = None,
        trace_gnn: bool = False,
        attention_trace: Any | None = None,
        capture_case: bool = False,
    ) -> dict[str, Any]:
        """Encode independent sequences in buckets, run the complete graph once.

        The frozen prefix ends at the insertion layer. Pooling those native
        states is exactly the adapter's ordinary span read. Graph write-back
        then resumes each sequence with its original native mask and RoPE.
        No neighbors, positive pairs or image rows are sampled here.
        """
        if len(self.insert_layers) != 1:
            raise ValueError("length-bucket execution currently requires one graph insertion")
        language = self.backbone.model.language_model
        if getattr(language, "has_sliding_layers", False):
            raise ValueError("length-bucket execution requires the Qwen2-VL full-attention decoder")
        if not chunks:
            raise ValueError("at least one complete sequence bucket is required")
        company_rows = [row for chunk in chunks for row in chunk["company_rows"]]
        evidence_rows = [row for chunk in chunks for row in chunk["evidence_rows"]]
        if sorted(company_rows) != list(range(graph_batch.num_companies)) or sorted(evidence_rows) != list(range(graph_batch.num_items)):
            raise ValueError("length buckets must cover every company and evidence item exactly once")
        device = language.layers[0].self_attn.q_proj.weight.device
        dtype = language.embed_tokens.weight.dtype
        graph = graph_batch.to(device)
        early = torch.zeros(graph.num_items, self.adapter.config.hidden_size, device=device, dtype=dtype)
        early_mask = torch.zeros(graph.num_items, device=device, dtype=torch.bool)
        pooled = torch.zeros_like(early)
        banks = []
        self._checkpoint_batch = None
        insertion = language.layers[self.insert_layers[0] - 1]
        for chunk in chunks:
            local_graph = chunk["graph"].to(device)
            rows, items = chunk["company_rows"], chunk["evidence_rows"]
            if local_graph.company_ids != [graph.company_ids[i] for i in rows]:
                raise ValueError("bucket company order differs from the global graph")
            if graph.evidence_ids is not None and local_graph.evidence_ids != [graph.evidence_ids[i] for i in items]:
                raise ValueError("bucket evidence order differs from the global graph")
            inputs = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                      for key, value in chunk["inputs"].items()}
            ids = inputs["input_ids"]
            validate_sequence_layout(local_graph, ids)
            if self.marker_token_ids is not None:
                validate_marker_positions(local_graph, ids, self.marker_token_ids)
            capture: dict[str, Any] = {}

            def capture_kwargs(_module, _args, kwargs):
                capture["kwargs"] = dict(kwargs)

            handle = insertion.register_forward_pre_hook(capture_kwargs, with_kwargs=True)
            self._prefix_capture = capture
            try:
                if attention_trace is not None:
                    attention_trace.set_context(local_graph, inputs, rows, items)
                with torch.no_grad(), self._call_context(local_graph, ids):
                    self._input_embeddings = self.backbone.model.get_input_embeddings()(ids)
                    self._current_image_grid_thw = inputs.get("image_grid_thw")
                    try:
                        self.backbone.model(**inputs, output_hidden_states=False, return_dict=True, use_cache=False)
                    except _PrefixComplete:
                        pass
            finally:
                handle.remove()
                if attention_trace is not None:
                    attention_trace.clear_context()
                self._prefix_capture = None
                self._input_embeddings = None
                self._visual_features = None
            if "hidden" not in capture or "kwargs" not in capture:
                raise RuntimeError("native decoder prefix did not reach the graph insertion")
            hidden = capture["hidden"]
            if local_graph.early_features is not None:
                early[items] = local_graph.early_features.to(dtype)
            if local_graph.early_feature_mask is not None:
                early_mask[items] = local_graph.early_feature_mask
            for local_row, global_row in enumerate(items):
                if int(local_graph.item_modality[local_row]) == FINANCE:
                    continue
                start, end = map(int, local_graph.item_spans[local_row].tolist())
                owner = int(local_graph.item_company[local_row])
                pooled[global_row] = hidden[owner, start:end].mean(0)
            banks.append((rows, items, local_graph, inputs, hidden, capture["kwargs"]))
        graph.early_features, graph.early_feature_mask = early, early_mask
        trace_gnn_values = {} if trace_gnn else None
        graph_result = self.adapter(
            graph,
            pooled_hidden=pooled,
            insertion_index=0,
            edge_mask=edge_mask,
            trace=trace_gnn_values,
        )
        if trace_gnn_values is not None:
            self._case_gnn_trace.update(trace_gnn_values)
        decisions = []
        case_found = False
        for rows, items, local_graph, inputs, hidden, kwargs in banks:
            if capture_case and self._case_capture["target_company_id"] in local_graph.company_ids:
                target_local = local_graph.company_ids.index(self._case_capture["target_company_id"])
                self._case_capture.update(
                    target_prefix_hidden=hidden[target_local : target_local + 1].detach(),
                    target_layer_kwargs=_slice_decoder_kwargs(kwargs, target_local, len(rows)),
                    target_company_position=local_graph.company_positions[target_local : target_local + 1].detach(),
                    target_decision_position=local_graph.decision_positions[target_local : target_local + 1].detach(),
                    target_input_ids=inputs["input_ids"][target_local].detach(),
                    target_attention_mask=inputs["attention_mask"][target_local].detach(),
                )
                self._case_capture["target_bucket"] = {
                    "graph": local_graph,
                    "inputs": inputs,
                    "target_local_row": target_local,
                    "batch_size": len(rows),
                }
                grid = inputs.get("image_grid_thw")
                image_rows = torch.nonzero(
                    (local_graph.item_company == target_local) & (local_graph.item_modality == VISION),
                    as_tuple=False,
                ).flatten()
                if grid is not None and image_rows.numel():
                    image_ids = local_graph.image_indices[image_rows].to(grid.device, dtype=torch.long)
                    self._case_capture["target_image_grid_thw"] = grid.index_select(0, image_ids).detach()
                self._case_capture["target_image_pixel_sha256"] = _case_image_hashes(
                    inputs, local_graph, target_local
                )
                target_kwargs = _slice_decoder_kwargs(kwargs, target_local, len(rows))
                position_embeddings = target_kwargs.get("position_embeddings")
                if position_embeddings is not None:
                    position_end = int(local_graph.decision_positions[target_local]) + 1
                    self._case_capture["target_rope_prefix_sha256"] = [
                        _tensor_sha256(part[..., :position_end, :]) for part in position_embeddings
                    ]
                case_found = True
            if attention_trace is not None:
                attention_trace.set_context(local_graph, inputs, rows, items)
            hidden = self.adapter.write_back(hidden, local_graph.company_positions,
                                             graph_result.company_states[rows], 0)
            for native_layer in language.layers[self.insert_layers[0]:]:
                # Call forward directly: checkpoint once here rather than also
                # invoking Transformers' checkpoint-aware layer __call__.
                def run_layer(states, layer=native_layer, layer_kwargs=kwargs):
                    output = layer.forward(states, **layer_kwargs)
                    return output[0] if isinstance(output, tuple) else output
                if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                    hidden = checkpoint(run_layer, hidden, use_reentrant=False)
                else:
                    hidden = run_layer(hidden)
            if attention_trace is not None:
                attention_trace.clear_context()
            hidden = language.norm(hidden)
            decisions.append(hidden[torch.arange(len(rows), device=device), local_graph.decision_positions])
        order = torch.tensor(company_rows, device=device).argsort()
        decision = torch.cat(decisions)[order]
        logits = self.classifier(decision.to(self.classifier.weight.dtype))
        result = {"logits": logits, "alignment_loss": graph_result.alignment_loss,
                  "graph_outputs": [graph_result], "backbone_identifier": self.backbone_identifier}
        if self.adapter.config.prediction_task == "regression":
            result["predictions"] = logits.float().squeeze(-1)
        else:
            result["probabilities"] = torch.softmax(logits.float(), dim=-1)
        self._active_graph_outputs = [graph_result]
        if capture_case:
            if not case_found:
                raise RuntimeError("target company was not found in a decoder bucket")
            self._case_capture.update(
                graph_batch=graph,
                company_ids=list(graph.company_ids),
                pooled_hidden=pooled.detach(),
            )
            target_row = graph.company_ids.index(self._case_capture["target_company_id"])
            self._case_capture["unmasked_graph_state"] = graph_result.company_states[target_row].detach()
            result["case_cache"] = self._case_capture
        if trace_gnn:
            result["gnn_trace"] = self._case_gnn_trace
        return result

    @torch.no_grad()
    def replay_case_cache(
        self, case_cache: dict[str, Any], edge_mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Recompute a cached case's graph message pass and target decoder suffix.

        The expensive frozen prefix and image/text encoding are reused. This is
        exact for this one-layer message-passing model: masks only change the
        target's incoming messages, while every other cached token state stays
        fixed. The same edge set and softmax groups are retained.
        """
        required = {
            "graph_batch", "pooled_hidden", "target_prefix_hidden", "target_layer_kwargs",
            "target_company_position", "target_decision_position", "target_company_id",
        }
        if required - case_cache.keys():
            raise ValueError(f"case cache is missing: {sorted(required - case_cache.keys())}")
        graph = case_cache["graph_batch"]
        if edge_mask is not None and edge_mask.shape != (graph.edge_index.shape[0],):
            raise ValueError("edge_mask must preserve one mask value per cached graph edge")
        pooled = case_cache["pooled_hidden"]
        gnn_trace: dict[str, Any] = {}
        graph_out = self.adapter(
            graph, pooled_hidden=pooled, insertion_index=0, edge_mask=edge_mask, trace=gnn_trace
        )
        target_row = graph.company_ids.index(case_cache["target_company_id"])
        bucket = case_cache.get("target_bucket", {})
        target_bucket_row = int(bucket.get("target_local_row", 0))
        replay_batch_size = int(bucket.get("batch_size", 1))
        if replay_batch_size < 1 or not 0 <= target_bucket_row < replay_batch_size:
            raise ValueError("cached target bucket row or batch size is invalid")
        hidden = case_cache["target_prefix_hidden"].expand(replay_batch_size, -1, -1).contiguous()
        company_positions = case_cache["target_company_position"].reshape(-1).expand(replay_batch_size)
        repeated_states = graph_out.company_states[target_row : target_row + 1].expand(replay_batch_size, -1)
        hidden = self.adapter.write_back(
            hidden, company_positions, repeated_states, 0,
        )
        kwargs = _repeat_decoder_kwargs(case_cache["target_layer_kwargs"], replay_batch_size)
        language = self.backbone.model.language_model
        for native_layer in language.layers[self.insert_layers[0] :]:
            output = native_layer.forward(hidden, **kwargs)
            hidden = output[0] if isinstance(output, tuple) else output
        hidden = language.norm(hidden)
        decision = hidden[target_bucket_row, int(case_cache["target_decision_position"].item())]
        logits = self.classifier(decision.to(self.classifier.weight.dtype)).float()
        probabilities = torch.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "probabilities": probabilities,
            "graph_state": graph_out.company_states[target_row],
            "gnn_trace": gnn_trace,
        }

    @torch.no_grad()
    def prefill_case_explanation(
        self, case_cache: dict[str, Any], reference_probability: float
    ) -> dict[str, Any]:
        """Re-run the target's original sequence bucket, write the cached graph state once,
        and return the target row's native decoder cache for an explanation continuation.

        Reusing the original bucket preserves the batched Qwen execution path that produced
        the audited classifier score. The explanation is appended as a second user turn, so
        no token or label used by the classifier is rewritten.
        """
        if "target_bucket" not in case_cache:
            raise ValueError("case cache has no original target bucket for deterministic explanation")
        bucket = case_cache["target_bucket"]
        graph = case_cache["graph_batch"]
        target_id = case_cache["target_company_id"]
        global_graph_result = self.adapter(
            graph, pooled_hidden=case_cache["pooled_hidden"], insertion_index=0
        )
        local_graph = bucket["graph"]
        rows = [graph.company_ids.index(company_id) for company_id in local_graph.company_ids]
        row_index = torch.tensor(rows, device=global_graph_result.company_states.device, dtype=torch.long)
        local_states = global_graph_result.company_states.index_select(0, row_index)
        target_local = int(bucket["target_local_row"])
        local_states = local_states.clone()
        local_states[target_local] = case_cache["unmasked_graph_state"]
        exact_result = self.replay_case_cache(case_cache)
        exact_probability = exact_result["probabilities"][1].detach()
        result = self(
            graph_batch=local_graph,
            graph_state_override=local_states,
            capture_case=True,
            case_target_id=target_id,
            use_cache=True,
            **bucket["inputs"],
        )
        cached_probability = result["probabilities"][target_local, 1].detach()
        original_probability = torch.as_tensor(
            reference_probability, device=exact_probability.device, dtype=exact_probability.dtype
        )
        probability_error = float((exact_probability - original_probability).abs())
        epsilon = torch.finfo(cached_probability.dtype).eps
        cached_probability_logit = torch.logit(cached_probability.clamp(epsilon, 1 - epsilon))
        original_probability_logit = torch.logit(original_probability.clamp(epsilon, 1 - epsilon))
        local_case = result["case_cache"]
        target_decision = int(local_case["target_decision_position"].item())
        prefix = local_case["target_prefix_hidden"]
        original_prefix = case_cache["target_prefix_hidden"]
        prefix_error = float(
            (prefix[:, :target_decision + 1].float() - original_prefix[:, :target_decision + 1].float()).abs().max()
        )
        rope_hashes_match = (
            local_case.get("target_rope_prefix_sha256")
            == case_cache.get("target_rope_prefix_sha256")
        )
        target_state = local_states[target_local]
        graph_state_error = float(
            (target_state.float() - case_cache["unmasked_graph_state"].float()).abs().max()
        )
        cache = result["past_key_values"]
        if not hasattr(cache, "batch_select_indices"):
            raise TypeError("native Qwen cache does not support selecting the target bucket row")
        row_selector = torch.tensor([target_local], device=exact_probability.device, dtype=torch.long)
        cache.batch_select_indices(row_selector)
        rope_deltas = getattr(self.backbone.model, "rope_deltas", None)
        if rope_deltas is None:
            raise RuntimeError("native Qwen forward did not retain multimodal RoPE deltas")
        target_rope_delta = rope_deltas[target_local : target_local + 1].detach()
        attention_mask = bucket["inputs"]["attention_mask"][target_local : target_local + 1].detach()
        return {
            "cache": cache,
            "attention_mask": attention_mask,
            "rope_delta": target_rope_delta,
            "past_length": int(cache.get_seq_length()),
            "probability": float(exact_probability),
            "reference_probability": float(original_probability),
            "probability_error": probability_error,
            "cached_generation_probability": float(cached_probability),
            "cached_generation_probability_drift": float((cached_probability - original_probability).abs()),
            "cached_generation_risk_logit_drift": float((cached_probability_logit - original_probability_logit).abs()),
            "target_prefix_hidden_max_error": prefix_error,
            "target_rope_prefix_match": rope_hashes_match,
            "graph_state_max_error": graph_state_error,
            "target_valid_tokens": int(attention_mask.sum()),
            "target_bucket_width": int(bucket["inputs"]["input_ids"].shape[1]),
            "target_input_ids": bucket["inputs"]["input_ids"][target_local].detach(),
        }

    def train(self, mode: bool = True) -> "QwenSMGA":
        super().train(mode)
        self.backbone.eval()
        if mode and self.gradient_checkpointing:
            # Keep stochastic/dropout submodules in eval while allowing the
            # checkpoint-aware decoder layers to recompute on backward.
            for layer in self.backbone.model.language_model.layers:
                layer.training = True
        return self

    def finish_backward(self) -> None:
        """Release graph references retained for activation-checkpoint recompute."""
        self._checkpoint_batch = None

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
