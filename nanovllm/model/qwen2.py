from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as functional

from nanovllm.engine.types import ModelInput
from nanovllm.kernels.rmsnorm import rms_norm
from nanovllm.kernels.paged_attention import batched_paged_decode_attention


@dataclass(frozen=True)
class Qwen2Dimensions:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    attention_bias: bool

    @classmethod
    def from_config(cls, config: Any) -> "Qwen2Dimensions":
        rope_parameters = getattr(config, "rope_parameters", None) or {}
        rope_type = rope_parameters.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(f"Unsupported RoPE type: {rope_type!r}")
        rope_theta = rope_parameters.get("rope_theta", getattr(config, "rope_theta", 10000.0))
        return cls(
            hidden_size=int(config.hidden_size),
            intermediate_size=int(config.intermediate_size),
            num_hidden_layers=int(config.num_hidden_layers),
            num_attention_heads=int(config.num_attention_heads),
            num_key_value_heads=int(config.num_key_value_heads),
            vocab_size=int(config.vocab_size),
            rms_norm_eps=float(config.rms_norm_eps),
            rope_theta=float(rope_theta),
            attention_bias=True,
        )


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        return rms_norm(hidden_states, self.weight, self.eps)


class Qwen2Attention(nn.Module):
    def __init__(self, dims: Qwen2Dimensions) -> None:
        super().__init__()
        self.num_heads = dims.num_attention_heads
        self.num_kv_heads = dims.num_key_value_heads
        self.head_dim = dims.hidden_size // dims.num_attention_heads
        if dims.hidden_size % dims.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.q_proj = nn.Linear(
            dims.hidden_size, self.num_heads * self.head_dim, bias=dims.attention_bias
        )
        self.k_proj = nn.Linear(
            dims.hidden_size, self.num_kv_heads * self.head_dim, bias=dims.attention_bias
        )
        self.v_proj = nn.Linear(
            dims.hidden_size, self.num_kv_heads * self.head_dim, bias=dims.attention_bias
        )
        self.o_proj = nn.Linear(dims.hidden_size, dims.hidden_size, bias=False)
        self.rope_theta = dims.rope_theta

    def _apply_rope(self, values: Tensor, positions: Tensor) -> Tensor:
        half_dim = self.head_dim // 2
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        frequencies = torch.arange(
            0, self.head_dim, 2, device=values.device, dtype=torch.float32
        ) / self.head_dim
        inv_freq = self.rope_theta ** (-frequencies)
        angles = positions.to(torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        cos = angles.cos().to(values.dtype)
        sin = angles.sin().to(values.dtype)
        rotated = torch.cat((-values[..., half_dim:], values[..., :half_dim]), dim=-1)
        return values * cos + rotated * sin

    def project(self, hidden_states: Tensor, positions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        token_count = hidden_states.shape[0]
        query = self.q_proj(hidden_states).view(token_count, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(token_count, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(token_count, self.num_kv_heads, self.head_dim)
        return (
            self._apply_rope(query, positions),
            self._apply_rope(key, positions),
            value,
        )

    def attend_prefill(
        self,
        query: Tensor,
        keys: Tensor,
        values: Tensor,
        start_position: int,
    ) -> Tensor:
        groups = self.num_heads // self.num_kv_heads
        keys = keys.repeat_interleave(groups, dim=0)
        values = values.repeat_interleave(groups, dim=0)
        query = query.transpose(0, 1)
        query_positions = start_position + torch.arange(query.shape[1], device=query.device)
        key_positions = torch.arange(keys.shape[1], device=query.device)
        allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        # Accumulate in FP32: the unscaled FP16 dot product can overflow for
        # real Qwen activations even when the scaled score is representable.
        scores = torch.matmul(query.float(), keys.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
        probabilities = torch.softmax(scores.float(), dim=-1).to(query.dtype)
        return torch.matmul(probabilities, values).transpose(0, 1).reshape(
            query.shape[1], self.num_heads * self.head_dim
        )

    def attend_prefill_batch(self, queries: list[Tensor], keys: list[Tensor],
                             values: list[Tensor], start_position: int) -> Tensor:
        """Batch same-shaped chunks; each sequence retains its own causal mask."""
        groups = self.num_heads // self.num_kv_heads
        query = torch.stack(queries).transpose(1, 2)
        key = torch.stack(keys).repeat_interleave(groups, dim=1)
        value = torch.stack(values).repeat_interleave(groups, dim=1)
        query_positions = start_position + torch.arange(query.shape[2], device=query.device)
        key_positions = torch.arange(key.shape[2], device=query.device)
        allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allowed[None, None, :, :], float('-inf'))
        probabilities = torch.softmax(scores, dim=-1).to(query.dtype)
        return torch.matmul(probabilities, value).transpose(1, 2).reshape(
            len(queries), query.shape[2], self.num_heads * self.head_dim
        )


class Qwen2MLP(nn.Module):
    def __init__(self, dims: Qwen2Dimensions) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dims.hidden_size, dims.intermediate_size, bias=False)
        self.up_proj = nn.Linear(dims.hidden_size, dims.intermediate_size, bias=False)
        self.down_proj = nn.Linear(dims.intermediate_size, dims.hidden_size, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down_proj(functional.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class Qwen2DecoderLayer(nn.Module):
    def __init__(self, dims: Qwen2Dimensions) -> None:
        super().__init__()
        self.self_attn = Qwen2Attention(dims)
        self.mlp = Qwen2MLP(dims)
        self.input_layernorm = RMSNorm(dims.hidden_size, dims.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(dims.hidden_size, dims.rms_norm_eps)


class Qwen2Backbone(nn.Module):
    def __init__(self, dims: Qwen2Dimensions) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(dims.vocab_size, dims.hidden_size)
        self.layers = nn.ModuleList(
            Qwen2DecoderLayer(dims) for _ in range(dims.num_hidden_layers)
        )
        self.norm = RMSNorm(dims.hidden_size, dims.rms_norm_eps)


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.dims = Qwen2Dimensions.from_config(config)
        self.model = Qwen2Backbone(self.dims)
        self.lm_head = nn.Linear(self.dims.hidden_size, self.dims.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, inputs: list[ModelInput], kv_cache: Any) -> list[Tensor]:
        if not inputs:
            return []
        lengths = [len(item.token_ids) for item in inputs]
        if any(length == 0 for length in lengths):
            raise ValueError("Model inputs must contain at least one token")
        token_ids = torch.tensor(
            [token for item in inputs for token in item.token_ids],
            dtype=torch.long, device=kv_cache.device,
        )
        positions = torch.tensor(
            [position for item in inputs for position in range(item.position, item.position + len(item.token_ids))],
            dtype=torch.long, device=kv_cache.device,
        )
        hidden = self.model.embed_tokens(token_ids)
        for layer_index, layer in enumerate(self.model.layers):
            residual = hidden
            normalized = layer.input_layernorm(hidden)
            query, keys, values = layer.self_attn.project(normalized, positions)
            attended_parts = [None] * len(inputs)
            decode_indices = []
            prefill_groups = {}
            query_parts = query.split(lengths)
            for index, (item, query_part, key_part, value_part) in enumerate(zip(
                inputs, query_parts, keys.split(lengths), values.split(lengths)
            )):
                kv_cache.write(layer_index, item.block_table, item.position, key_part, value_part)
                context_length = item.position + len(item.token_ids)
                if not item.is_prefill and len(item.token_ids) == 1:
                    decode_indices.append(index)
                else:
                    prefill_groups.setdefault((item.position, len(item.token_ids)), []).append(index)
            for (position, _), indices in prefill_groups.items():
                cached = [kv_cache.read_prefix(layer_index, inputs[index].block_table,
                          inputs[index].position + len(inputs[index].token_ids)) for index in indices]
                if len(indices) == 1:
                    index = indices[0]
                    attended_parts[index] = layer.self_attn.attend_prefill(
                        query_parts[index], *cached[0], position)
                else:
                    batch = layer.self_attn.attend_prefill_batch(
                        [query_parts[index] for index in indices],
                        [pair[0] for pair in cached], [pair[1] for pair in cached], position)
                    for offset, index in enumerate(indices):
                        attended_parts[index] = batch[offset]
            if decode_indices:
                decoded = batched_paged_decode_attention(
                    torch.cat([query_parts[index] for index in decode_indices]),
                    kv_cache.key_cache[layer_index], kv_cache.value_cache[layer_index],
                    [inputs[index].block_table for index in decode_indices],
                    [inputs[index].position + 1 for index in decode_indices],
                    layer.self_attn.num_kv_heads, kv_cache.block_size,
                )
                for offset, index in enumerate(decode_indices):
                    attended_parts[index] = decoded[offset].reshape(1, -1)
            hidden = residual + layer.self_attn.o_proj(torch.cat(attended_parts, dim=0))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        final_indices = torch.tensor(
            [sum(lengths[:index + 1]) - 1 for index in range(len(lengths))],
            dtype=torch.long, device=kv_cache.device,
        )
        return list(self.lm_head(self.model.norm(hidden.index_select(0, final_indices))).float().unbind(0))

