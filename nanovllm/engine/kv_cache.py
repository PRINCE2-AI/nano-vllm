import torch
from torch import Tensor

from nanovllm.kernels.kv_cache_ops import write_kv_cache


class PagedKVCache:
    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if min(num_layers, num_blocks, num_kv_heads, block_size, head_dim) <= 0:
            raise ValueError("KV-cache dimensions must be positive")
        self.block_size = block_size
        self.device = device
        shape = (num_layers, num_blocks, num_kv_heads, block_size, head_dim)
        self.key_cache = torch.empty(shape, device=device, dtype=dtype)
        self.value_cache = torch.empty_like(self.key_cache)

    def write(
        self,
        layer_index: int,
        block_table: list[int],
        start_position: int,
        keys: Tensor,
        values: Tensor,
    ) -> None:
        slots: list[int] = []
        for offset in range(keys.shape[0]):
            logical_block, block_offset = divmod(start_position + offset, self.block_size)
            if logical_block >= len(block_table):
                raise RuntimeError(f"block table is too short for position {start_position + offset}")
            slots.append(block_table[logical_block] * self.block_size + block_offset)
        slot_mapping = torch.tensor(slots, device=keys.device, dtype=torch.long)
        write_kv_cache(
            keys,
            values,
            self.key_cache[layer_index],
            self.value_cache[layer_index],
            slot_mapping,
        )

    def read_prefix(
        self, layer_index: int, block_table: list[int], token_count: int
    ) -> tuple[Tensor, Tensor]:
        if token_count <= 0:
            raise ValueError("token_count must be positive")
        required = (token_count + self.block_size - 1) // self.block_size
        if required > len(block_table):
            raise RuntimeError("block table is too short for requested cache prefix")
        key_pages = [
            self.key_cache[layer_index, block_id]
            for block_id in block_table[:required]
        ]
        value_pages = [
            self.value_cache[layer_index, block_id]
            for block_id in block_table[:required]
        ]
        keys = torch.cat(key_pages, dim=1)[:, :token_count, :]
        values = torch.cat(value_pages, dim=1)[:, :token_count, :]
        return keys, values

    def copy_block(self, source_id: int, target_id: int) -> None:
        self.key_cache[:, target_id].copy_(self.key_cache[:, source_id])
        self.value_cache[:, target_id].copy_(self.value_cache[:, source_id])
