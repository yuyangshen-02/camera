"""Llama 3.2 Vision bridge for CAMERA's summary and decision sequence."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from PIL import Image, ImageOps
from torch.utils.checkpoint import checkpoint


DEFAULT_MODEL = "models/Llama-3.2-11B-Vision-Instruct-bnb-4bit"
MARKERS = {
    "company": "<|reserved_special_token_0|>",
    "decision": "<|reserved_special_token_1|>",
    "no_risk": "<|reserved_special_token_4|>",
    "risk": "<|reserved_special_token_5|>",
}
SUMMARY_PROMPT = (
    "Summarize the supplied evidence and important gaps. Cite source identifiers attached "
    "to claims. Describe images only when their content supports the claim. Do not give a risk "
    "label or infer undisclosed financial figures or facts about other companies."
)


@dataclass
class PrefixBank:
    company: torch.Tensor
    early: dict
    middle: dict
    kv: dict
    cross_mask: torch.Tensor | None
    position: int


class ReplayCache:
    """Fixed evidence KVs, with optional appends during summary generation."""

    def __init__(self, pairs, device, append_capacity=0, staged_layers=()):
        self.layers = {}
        for index, (keys, values) in pairs.items():
            if index not in staged_layers:
                keys, values = keys.to(device), values.to(device)
            self.layers[index] = SimpleNamespace(keys=keys, values=values)
        self.append_capacity = append_capacity
        self.buffers = {}

    def update(self, keys, values, layer_idx, cache_kwargs=None):
        previous = self.layers[layer_idx]
        if not self.append_capacity:
            return torch.cat((previous.keys, keys), dim=-2), torch.cat((previous.values, values), dim=-2)
        start = previous.keys.shape[-2]
        end = start + keys.shape[-2]
        if layer_idx not in self.buffers:
            buffers = []
            for original in (previous.keys, previous.values):
                buffer = original.new_empty((*original.shape[:-2], start + self.append_capacity, original.shape[-1]))
                buffer[..., :start, :].copy_(original)
                buffers.append(buffer)
            self.buffers[layer_idx] = buffers
        key_buffer, value_buffer = self.buffers[layer_idx]
        key_buffer[..., start:end, :].copy_(keys)
        value_buffer[..., start:end, :].copy_(values)
        previous.keys, previous.values = key_buffer[..., :end, :], value_buffer[..., :end, :]
        return previous.keys, previous.values


def cross_attention_spans(tile_attention, tokens_per_tile):
    """Return query intervals that share the same set of visible visual tokens."""
    visible = tile_attention[0].flatten(1).bool()
    changes = torch.where((visible[1:] != visible[:-1]).any(dim=1))[0].add(1).tolist()
    boundaries = [0, *changes, len(visible)]
    offsets = torch.arange(tokens_per_tile)
    return [
        (start, end, None if not visible[start].any() else
         (torch.where(visible[start])[0][:, None] * tokens_per_tile + offsets).flatten())
        for start, end in zip(boundaries, boundaries[1:])
    ]


def grouped_visual_sdpa(queries, keys, values, scale, mask=None):
    """Broadcast each KV head across its query group without copying it."""
    batch, heads, length, width = queries.shape
    kv_heads, visual_length = keys.shape[1:3]
    groups = heads // kv_heads
    queries = queries.reshape(batch * kv_heads, groups, length, width)
    keys = keys.reshape(batch * kv_heads, 1, visual_length, width).expand(-1, groups, -1, -1)
    values = values.reshape(batch * kv_heads, 1, visual_length, width).expand_as(keys)
    kernel = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if queries.is_cuda else nullcontext()
    with kernel:
        result = F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask, scale=scale)
    return result.reshape(batch, heads, length, width)


def chunked_causal_prefill(module, hidden_states, attention_mask, position_embeddings,
                           past_key_values, cache_position, **kwargs):
    """Use the full causal prefix while bounding the self-attention workspace."""
    from transformers.models.mllama.modeling_mllama import apply_rotary_pos_emb

    batch, length, _ = hidden_states.shape
    queries = module.q_proj(hidden_states).view(batch, length, module.num_heads, module.head_dim).transpose(1, 2)
    keys = module.k_proj(hidden_states).view(batch, length, module.num_key_value_heads, module.head_dim).transpose(1, 2)
    values = module.v_proj(hidden_states).view(batch, length, module.num_key_value_heads, module.head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    queries, keys = apply_rotary_pos_emb(queries, keys, cos, sin)
    keys, values = past_key_values.update(
        keys, values, module.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position},
    )
    output = torch.empty_like(queries)
    for start in range(0, length, 512):
        end = min(length, start + 512)
        if attention_mask is None:
            width = (end + 7) // 8 * 8
            allowed = torch.arange(width, device=queries.device) <= cache_position[start:end, None]
            mask = queries.new_zeros((1, 1, end - start, width))
            mask.masked_fill_(~allowed, torch.finfo(queries.dtype).min)
            mask = mask[..., :end]
        else:
            mask = attention_mask[..., start:end, :end]
        output[:, :, start:end] = grouped_visual_sdpa(
            queries[:, :, start:end], keys[:, :, :end], values[:, :, :end], module.scaling, mask,
        )
    return module.o_proj(output.transpose(1, 2).reshape(batch, length, -1).contiguous()), None


def compact_vision_attention(spans=None):
    """Apply native projections and SDPA over the visible key ranges."""
    def forward(module, hidden_states, cross_attention_states, past_key_values, cache_position, **kwargs):
        batch, length, _ = hidden_states.shape
        queries = module.q_proj(hidden_states).view(batch, length, module.num_heads, module.head_dim)
        queries = module.q_norm(queries.transpose(1, 2))
        if cross_attention_states is None:
            layer = past_key_values.layers[module.layer_idx]
            keys = layer.keys.to(queries.device)
            values = layer.values.to(queries.device)
            output = grouped_visual_sdpa(queries, keys, values, module.scaling)
            return module.o_proj(output.transpose(1, 2).reshape(batch, length, -1).contiguous()), None
        vision = cross_attention_states.to(device=queries.device, dtype=queries.dtype)
        keys = module.k_proj(vision).view(batch, -1, module.num_key_value_heads, module.head_dim)
        values = module.v_proj(vision).view(batch, -1, module.num_key_value_heads, module.head_dim)
        del vision
        keys = module.k_norm(keys.transpose(1, 2))
        values = values.transpose(1, 2)
        keys, values = past_key_values.update(keys, values, module.layer_idx, {"cache_position": cache_position})
        output = torch.empty_like(queries)
        for start, end, indices in spans:
            # Native Mllama lets fully masked rows attend to every key before gating the MLP.
            k, v = keys, values
            if indices is not None:
                k, v = keys.index_select(-2, indices), values.index_select(-2, indices)
            output[:, :, start:end, :] = grouped_visual_sdpa(queries[:, :, start:end, :], k, v, module.scaling)
        return module.o_proj(output.transpose(1, 2).reshape(batch, length, -1).contiguous()), None
    return forward


def image_value_means(values, tile_mask, cross_attention):
    """Pool valid vision tokens per image, then map the native values to language width."""
    _, heads, _, head_width = values.shape
    images, tiles = tile_mask.shape
    spans = values[0].reshape(heads, images, tiles, -1, head_width).permute(1, 2, 3, 0, 4)
    means = torch.stack([span[mask].float().mean((0, 1)) for span, mask in zip(spans, tile_mask)])
    means = means.to(values.dtype).repeat_interleave(cross_attention.num_key_value_groups, dim=1)
    return cross_attention.o_proj(means.flatten(1)).float()


class PooledEvidenceReady(Exception):
    """Stop frozen prefill when a graph neighbor only needs pooled evidence."""


class PaperLlama:
    def __init__(self, model_path=DEFAULT_MODEL, insert_layer=20, tail_qlora=False,
                 summary_tokens=64, vision_dtype=None, token_budget=8192):
        import bitsandbytes as bnb
        from transformers import AutoProcessor, MllamaForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        base = MllamaForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, device_map={"": 0},
            dtype=torch.float32, attn_implementation="sdpa",
        )
        if not getattr(base, "is_loaded_in_4bit", False):
            raise ValueError("CAMERA expects the existing bitsandbytes NF4 checkpoint")
        self._setup(base, self.processor, insert_layer, tail_qlora, summary_tokens, token_budget)
        if vision_dtype is None:
            vision_dtype = (
                torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            )
        self.base.model.vision_model.to(dtype=vision_dtype)
        self.base.model.multi_modal_projector.to(dtype=vision_dtype)
        for root in (self.base.model.vision_model, self.base.model.multi_modal_projector):
            for module in root.modules():
                if isinstance(module, bnb.nn.Linear4bit):
                    module.compute_dtype = vision_dtype
                    module.compute_type_is_set = True
        for module in self.language.modules():
            if isinstance(module, bnb.nn.Linear4bit):
                module.compute_dtype = torch.float32
                module.compute_type_is_set = True

    def _setup(self, base, processor, insert_layer, tail_qlora, summary_tokens, token_budget):
        self.image_readers = ThreadPoolExecutor(max_workers=4)
        self.base = base.eval().requires_grad_(False)
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.language = self.base.model.language_model
        self.width = self.base.config.text_config.hidden_size
        self.device = self.language.embed_tokens.weight.device
        self.dtype = self.language.embed_tokens.weight.dtype
        self.cross = set(self.language.cross_attention_layers)
        self.insert = insert_layer
        self.vision_layer = max((i for i in self.cross if i < insert_layer), default=None)
        if self.vision_layer is None or not 0 < insert_layer < len(self.language.layers):
            raise ValueError("The adapter needs a preceding vision cross-attention layer and a subsequent decoder layer")
        if summary_tokens < 1 or token_budget < 1:
            raise ValueError("Summary and context budgets must be positive")
        self.summary_tokens, self.token_budget = summary_tokens, token_budget
        self.marker = {role: self._single_token(value) for role, value in MARKERS.items()}
        if len(set(self.marker.values())) != len(self.marker):
            raise ValueError("CAMERA markers must be distinct existing vocabulary tokens")
        stop_ids = self.base.generation_config.eos_token_id
        self.stop = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids or [])
        eos = self.tokenizer.eos_token_id
        if eos is not None:
            self.stop.add(eos)
        self.banned = sorted(
            token for token in (set(self.tokenizer.all_special_ids) | set(self.marker.values())) - self.stop
            if token < self.base.config.text_config.vocab_size
        )
        # Start a native assistant turn after the company state.
        self.assistant = self.tokenizer.encode(
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False
        )
        self.qlora = None
        if tail_qlora:
            from qlora import TailQLoRA
            self.qlora = TailQLoRA(self.language, insert_layer, rank=8, alpha=16)

    def _single_token(self, value):
        ids = self.tokenizer.encode(value, add_special_tokens=False)
        if len(ids) != 1 or ids[0] >= self.base.config.text_config.vocab_size:
            raise ValueError(f"Expected a single language vocabulary ID for {value}")
        return ids[0]

    def _encode(self, text):
        for token in self.tokenizer.all_special_tokens:
            text = text.replace(token, " ")
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.no_grad()
    def _prepare_image(self, item):
        with Image.open(item["path"]) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return self.processor.image_processor(images=[[rgb]], return_tensors="pt")

    def pack(self, items, *, mask_device=None):
        from transformers.models.mllama.processing_mllama import (
            convert_sparse_cross_attention_mask_to_dense, get_cross_attention_token_mask,
        )

        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": SUMMARY_PROMPT}]}],
            tokenize=False, add_generation_prompt=False,
        )
        ending = "<|eot_id|>"
        if not prompt.endswith(ending):
            raise RuntimeError("Unexpected Mllama user chat template")
        ids = self.tokenizer.encode(prompt[:-len(ending)], add_special_tokens=False)
        spans, image_items = {}, []
        image_id = self.base.config.image_token_index
        for item in items:
            if item["modality"] == "finance":
                continue
            ids.extend(self._encode(f"\n[Source {item['source_id']}] "))
            if item["modality"] == "text":
                start = len(ids)
                ids.extend(self._encode(item["text"]))
                if start == len(ids):
                    raise ValueError(f"Evidence {item['id']} tokenizes to an empty span")
                spans[item["id"]] = (start, len(ids))
            else:
                ids.append(image_id)
                image_items.append(item)
        ids.append(self.marker["company"])
        if len(ids) + len(self.assistant) + self.summary_tokens + 1 > self.token_budget:
            raise ValueError(f"Evidence needs {len(ids)} prefix tokens. Raise the context budget or preselect evidence.")
        tokens = torch.tensor([ids], device=self.device)
        inputs = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}
        visual_early, tile_mask = {}, None
        if image_items:
            streams, valid_masks = [], []
            from collections import deque

            visual_model = self.base.model.vision_model
            visual_device = self.device if len(image_items) <= 16 else (mask_device or self.device)
            batch_size = 2
            groups = iter(image_items[i:i + batch_size] for i in range(0, len(image_items), batch_size))
            pending = deque()
            for group in groups:
                pending.append((group, [self.image_readers.submit(self._prepare_image, item) for item in group]))
                if len(pending) == 2:
                    break
            while pending:
                group, futures = pending.popleft()
                queued = next(groups, None)
                if queued:
                    pending.append((queued, [self.image_readers.submit(self._prepare_image, item) for item in queued]))
                rows = [future.result() for future in futures]
                encoded = {key: torch.cat([row[key] for row in rows]).to(self.device)
                           for key in ("pixel_values", "aspect_ratio_ids", "aspect_ratio_mask")}
                encoded["pixel_values"] = encoded["pixel_values"].to(visual_model.patch_embedding.weight.dtype)
                vision = visual_model(**encoded).last_hidden_state
                projections = self.base.model.multi_modal_projector(vision)[:, 0].to(self.dtype)
                for item, projected, valid in zip(group, projections, encoded["aspect_ratio_mask"][:, 0].bool()):
                    visual_early[item["id"]] = projected[valid].float().mean((0, 1)).cpu()
                    streams.append(projected.to(visual_device))
                    valid_masks.append(valid)
            tile_mask = torch.stack(valid_masks)
            sparse = get_cross_attention_token_mask(ids, image_id)
            dense = convert_sparse_cross_attention_mask_to_dense(
                [sparse], num_tiles=[tile_mask.sum(dim=1).tolist()],
                max_num_tiles=tile_mask.shape[1], length=len(ids),
            )
            # Every continuation token inherits this valid visual attention domain.
            dense[0, -1] = tile_mask.cpu().numpy()
            inputs["cross_attention_states"] = torch.stack(streams).flatten(0, 1).contiguous()
            inputs["cross_attention_mask"] = torch.from_numpy(dense).to(mask_device or self.device)
        return inputs, spans, image_items, visual_early, tile_mask

    @torch.no_grad()
    def capture(self, items, *, features_only=False, archive_decision=False):
        inputs, spans, image_items, early, tile_mask = self.pack(items, mask_device="cpu")
        ids = inputs["input_ids"]
        position = ids.shape[1] - 1
        stop_at_insertion = features_only or archive_decision
        if archive_decision:
            ids = torch.cat((ids, ids.new_tensor([[self.marker["decision"]]])), dim=1)
            inputs["attention_mask"] = torch.ones_like(ids)
            if tile_mask is not None:
                mask = inputs["cross_attention_mask"]
                inputs["cross_attention_mask"] = torch.cat((mask, mask[:, -1:]), dim=1)
        embeds = self.language.embed_tokens(ids)
        for key, (lo, hi) in spans.items():
            early[key] = embeds[0, lo:hi].float().mean(0).cpu()

        row_mask, attention, positions = None, None, None
        if tile_mask is not None:
            tile_attention = inputs["cross_attention_mask"]
            vision_spans = cross_attention_spans(tile_attention, self.base.model.vision_model.num_patches)
            positions = vision_spans[-1][2]
            attention = compact_vision_attention([
                (start, end, None if indices is None else indices.to(self.device))
                for start, end, indices in vision_spans
            ])
            row_mask = tile_attention.flatten(2).any(-1)[:, None, :, None].to(self.device, self.dtype)
        saved = {}

        def record_company(module, args, hidden):
            saved["middle"] = {
                key: hidden[0, lo:hi].float().mean(0).cpu() for key, (lo, hi) in spans.items()
            }
            if archive_decision:
                saved["decision_input"] = hidden.detach().cpu()
            if stop_at_insertion:
                raise PooledEvidenceReady
            saved["company"] = hidden[:, -1:].detach().cpu()

        # Each completed layer's KVs are independent of the next layer's prefill.
        def offload(index):
            def completed(module, args, kwargs, output):
                layer_cache = kwargs["past_key_values"].layers[index]
                if index == self.vision_layer and tile_mask is not None:
                    pooled = image_value_means(layer_cache.values, tile_mask, module.cross_attn).cpu()
                    saved["visual"] = {item["id"]: row for item, row in zip(image_items, pooled)}
                if stop_at_insertion:
                    layer_cache.keys = layer_cache.values = None
                else:
                    layer_cache.keys = layer_cache.keys.cpu()
                    layer_cache.values = layer_cache.values.cpu()
            return completed

        with ExitStack() as hooks:
            handle = self.language.layers[self.insert - 1].register_forward_hook(record_company)
            hooks.callback(handle.remove)
            for index, layer in enumerate(self.language.layers):
                handle = layer.register_forward_hook(offload(index), with_kwargs=True)
                hooks.callback(handle.remove)
                if attention is not None and index in self.cross:
                    module = layer.cross_attn
                    original = module.forward
                    module.forward = MethodType(attention, module)
                    hooks.callback(setattr, module, "forward", original)
                if position >= 2048 and index not in self.cross:
                    module = layer.self_attn
                    original = module.forward
                    module.forward = MethodType(chunked_causal_prefill, module)
                    hooks.callback(setattr, module, "forward", original)
            try:
                out = self.language(
                    inputs_embeds=embeds, attention_mask=inputs["attention_mask"],
                    cross_attention_states=inputs.get("cross_attention_states"),
                    full_text_row_masked_out_mask=row_mask,
                    use_cache=True, return_dict=True,
                )
            except PooledEvidenceReady:
                saved["middle"].update(saved.get("visual", {}))
                if archive_decision:
                    # The projected vision tower runs in BF16. Its expansion to FP32
                    # can be reversed losslessly before storing the projected image tokens.
                    visual = inputs.get("cross_attention_states")
                    if visual is not None:
                        visual = visual.to(device="cpu", dtype=self.base.model.vision_model.patch_embedding.weight.dtype)
                    return {
                        "hidden": saved["decision_input"], "position": position,
                        "vision": visual, "vision_spans": vision_spans if tile_mask is not None else [],
                        "vision_rows": row_mask.bool().cpu() if row_mask is not None else None,
                        "early": early, "middle": saved["middle"],
                    }
                return early, saved["middle"]

        cache, cross_mask = {}, None
        if positions is not None:
            cross_mask = torch.zeros((1, 1, 1, len(positions)), dtype=self.dtype)
        for index, layer_cache in enumerate(out.past_key_values.layers):
            if not layer_cache.is_initialized:
                continue
            k, v = layer_cache.keys, layer_cache.values
            if index in self.cross:
                cache[index] = k.index_select(-2, positions), v.index_select(-2, positions)
            elif index >= self.insert:
                cache[index] = k[..., :position, :].contiguous(), v[..., :position, :].contiguous()
            else:
                cache[index] = k, v
        saved["middle"].update(saved.get("visual", {}))
        return PrefixBank(saved["company"], early, saved["middle"], cache, cross_mask, position)

    @torch.no_grad()
    def prepare_decision_tail(self, encoded):
        """Rebuild only upper-layer evidence KVs from the pre-encoded insertion state."""
        from transformers.cache_utils import DynamicCache

        stop = encoded["position"]
        hidden = encoded["hidden"][:, :stop].to(self.device)
        tail = encoded["hidden"][:, stop:].contiguous()
        vision = encoded["vision"]
        mask = None
        if vision is not None:
            query_spans = [(lo, min(hi, stop), None if cols is None else cols.to(self.device))
                           for lo, hi, cols in encoded["vision_spans"] if lo < stop]
            attention = compact_vision_attention(query_spans)
            rows = encoded["vision_rows"][:, :, :stop].to(self.device, self.dtype)
            visible = encoded["vision_spans"][-1][2]
            mask = torch.zeros((1, 1, 1, len(visible)), dtype=self.dtype)

        positions = torch.arange(stop, device=self.device)
        rotary = self.language.rotary_emb(hidden, positions[None])
        memory = DynamicCache(config=self.language.config)
        pairs = {}
        for index in range(self.insert, len(self.language.layers)):
            cross = index in self.cross
            if cross and vision is None:
                continue
            layer = self.language.layers[index]
            with ExitStack() as hooks:
                module = layer.cross_attn if cross else layer.self_attn
                if cross or stop >= 2048:
                    original = module.forward
                    module.forward = MethodType(attention if cross else chunked_causal_prefill, module)
                    hooks.callback(setattr, module, "forward", original)
                hidden = layer(hidden, attention_mask=None, position_ids=positions[None],
                               past_key_values=memory, cache_position=positions,
                               position_embeddings=rotary, use_cache=True,
                               cross_attention_states=vision if cross else None,
                               cross_attention_mask=None, full_text_row_masked_out_mask=rows if cross else None)
            cache = memory.layers[index]
            keys, values = cache.keys.cpu(), cache.values.cpu()
            if cross:
                keys, values = keys.index_select(-2, visible), values.index_select(-2, visible)
            pairs[index] = keys.contiguous(), values.contiguous()
            cache.keys = cache.values = None
        return tail, pairs, mask, stop

    def replay_archived_decision(self, bank, delta):
        hidden, pairs, mask, start = bank
        hidden = hidden.to(self.device)
        hidden = torch.cat((hidden[:, :1] + delta.to(self.dtype), hidden[:, 1:]), dim=1)
        staged = self.cross if sum(k.nbytes + v.nbytes for k, v in pairs.values()) > 16 * 2**30 else ()
        cache = ReplayCache(pairs, self.device, staged_layers=staged)
        positions = torch.arange(start, start + 2, device=self.device)
        hidden = self._layers(hidden, positions, cache, self.insert, len(self.language.layers),
                              mask.to(self.device) if mask is not None else None, lora_rows=(0, 1))
        return self.language.norm(hidden[:, -1:]).squeeze(1).float()

    def _layers(self, hidden, positions, cache, start, end, cross_mask, lora_rows=()):
        rotary = self.language.rotary_emb(hidden, positions[None])
        causal, cross, row = None, None, None
        if positions.numel() > 1:
            keys = torch.arange(positions[-1] + 1, device=hidden.device)
            causal = keys[None, None, None, :] <= positions[None, None, :, None]
        if cross_mask is not None:
            cross = cross_mask.expand(-1, -1, hidden.shape[1], -1)
            row = torch.ones((*cross.shape[:-1], 1), device=hidden.device, dtype=hidden.dtype)
        for index in range(start, end):
            is_cross = index in self.cross
            if is_cross and cross is None:
                continue
            layer = self.language.layers[index]
            mask = None if is_cross else causal
            visual_mask, visual_row = (cross, row) if is_cross else (None, None)

            def run(states, module=layer, attn=mask, cross_attn=visual_mask, row_mask=visual_row):
                scope = self.qlora.activate(lora_rows) if self.qlora is not None else nullcontext()
                with scope, ExitStack() as hooks:
                    if cross_attn is not None:
                        attention = module.cross_attn
                        original = attention.forward
                        attention.forward = MethodType(compact_vision_attention(), attention)
                        hooks.callback(setattr, attention, "forward", original)
                    return module(
                        states, attention_mask=attn, cross_attention_states=None,
                        cross_attention_mask=cross_attn, full_text_row_masked_out_mask=row_mask,
                        position_ids=positions[None], cache_position=positions,
                        position_embeddings=rotary, past_key_values=cache, use_cache=False,
                    )

            hidden = checkpoint(run, hidden, use_reentrant=False) if torch.is_grad_enabled() else run(hidden)
        return hidden

    def _cross_mask(self, bank):
        return bank.cross_mask.to(self.device) if bank.cross_mask is not None else None

    def _embed(self, tokens):
        return self.language.embed_tokens(torch.tensor([tokens], device=self.device, dtype=torch.long))

    @torch.no_grad()
    def generate_summary(self, bank, delta):
        staged_layers = self.cross if sum(k.nbytes + v.nbytes for k, v in bank.kv.values()) > 20 * 2**30 else ()
        cache = ReplayCache(bank.kv, self.device,
                            append_capacity=len(self.assistant) + self.summary_tokens + 1,
                            staged_layers=staged_layers)
        cross_mask = self._cross_mask(bank)
        layer_count = len(self.language.layers)
        c = bank.position

        def step(tokens, start, with_company=False):
            lower_positions = torch.arange(start, start + len(tokens), device=self.device)
            lower = self._layers(self._embed(tokens), lower_positions, cache, 0, self.insert, cross_mask)
            if with_company:
                lower = torch.cat((bank.company.to(self.device) + delta.to(self.dtype), lower), dim=1)
            positions = torch.arange(start - int(with_company), start + len(tokens), device=self.device)
            hidden = self._layers(lower, positions, cache, self.insert, layer_count, cross_mask,
                                  lora_rows=(0,) if with_company else ())
            return self.base.lm_head(self.language.norm(hidden[:, -1:]))[0, 0]

        tokens = []
        logits = step(self.assistant, c + 1, with_company=True)
        for index in range(self.summary_tokens):
            logits[self.banned] = -torch.inf
            token = int(logits.argmax())
            if token in self.stop:
                break
            tokens.append(token)
            if index + 1 < self.summary_tokens:
                logits = step([token], c + len(self.assistant) + len(tokens))
        return tokens

    def replay(self, bank, delta, summary, *, summary_logits=False, decision=True):
        end = [self.marker["decision"]] if decision else []
        tokens = self.assistant + list(summary) + end
        if bank.position + 1 + len(tokens) > self.token_budget:
            raise ValueError("Continuation exceeds the configured context budget")
        # Leave space for autograd workspaces in image-heavy continuation replay.
        staged_layers = ()
        if sum(k.nbytes + v.nbytes for k, v in bank.kv.values()) > 20 * 2**30:
            staged_layers = self.cross
        cache = ReplayCache(bank.kv, self.device, staged_layers=staged_layers)
        cross_mask = self._cross_mask(bank)
        positions = torch.arange(bank.position, bank.position + 1 + len(tokens), device=self.device)
        with torch.no_grad():
            extra = self._layers(self._embed(tokens), positions[1:], cache, 0, self.insert, cross_mask)
        hidden = torch.cat((bank.company.to(self.device) + delta.to(self.dtype), extra), dim=1)
        marker_rows = (0, hidden.shape[1] - 1) if decision else (0,)
        hidden = self._layers(hidden, positions, cache, self.insert, len(self.language.layers),
                              cross_mask, lora_rows=marker_rows)
        result = self.language.norm(hidden[:, -1:]).squeeze(1).float()
        if summary_logits:
            # The last assistant-header token predicts the first summary token.
            offset = len(self.assistant)
            return self.base.lm_head(self.language.norm(hidden[:, offset:offset + len(summary)])).float()
        return result
