import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _write_kv_kernel(
        K, V, KC, VC, SLOTS,
        NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        token = tl.program_id(0)
        kv_head = tl.program_id(1)
        slot = tl.load(SLOTS + token)
        block_id = slot // BLOCK_SIZE
        block_offset = slot % BLOCK_SIZE
        dims = tl.arange(0, BLOCK_D)
        mask = dims < HEAD_DIM
        source = (token * NUM_KV_HEADS + kv_head) * HEAD_DIM + dims
        target = ((block_id * NUM_KV_HEADS + kv_head) * BLOCK_SIZE + block_offset) * HEAD_DIM + dims
        key = tl.load(K + source, mask, other=0)
        value = tl.load(V + source, mask, other=0)
        tl.store(KC + target, key, mask)
        tl.store(VC + target, value, mask)


def write_kv_cache(
    keys: Tensor, values: Tensor, key_cache: Tensor, value_cache: Tensor, slot_mapping: Tensor
) -> None:
    if keys.shape != values.shape or keys.ndim != 3:
        raise ValueError("keys and values must have matching [tokens, kv_heads, head_dim] shapes")
    if slot_mapping.numel() != keys.shape[0]:
        raise ValueError("slot_mapping must contain one entry per token")
    if triton is not None and keys.is_cuda:
        triton_block_size = key_cache.shape[2]
        _write_kv_kernel[(keys.shape[0], keys.shape[1])](
            keys, values, key_cache, value_cache, slot_mapping,
            keys.shape[1], keys.shape[2], triton_block_size,
            triton.next_power_of_2(keys.shape[2]),
        )
        return
    slots = slot_mapping.to(device=keys.device, dtype=torch.long)
    block_ids = torch.div(slots, key_cache.shape[2], rounding_mode="floor")
    offsets = slots.remainder(key_cache.shape[2])
    for token in range(keys.shape[0]):
        key_cache[block_ids[token], :, offsets[token], :] = keys[token]
        value_cache[block_ids[token], :, offsets[token], :] = values[token]
