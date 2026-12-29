import math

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
    def _paged_decode_kernel(
        Q, KC, VC, TABLE, LENGTHS, OUT,
        NUM_KV_HEADS: tl.constexpr, NUM_HEADS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
        BLOCK_TABLE_STRIDE: tl.constexpr, SCALE: tl.constexpr,
    ):
        sequence = tl.program_id(0)
        head = tl.program_id(1)
        kv_head = head // (NUM_HEADS // NUM_KV_HEADS)
        dims = tl.arange(0, BLOCK_D)
        context = tl.load(LENGTHS + sequence)
        q = tl.load(Q + (sequence * NUM_HEADS + head) * HEAD_DIM + dims, dims < HEAD_DIM, other=0).to(tl.float32)
        running_max = -float("inf")
        running_sum = 0.0
        running_value = tl.zeros((BLOCK_D,), dtype=tl.float32)
        page_count = tl.cdiv(context, BLOCK_SIZE)
        offsets = tl.arange(0, BLOCK_SIZE)
        for page in range(page_count):
            physical = tl.load(TABLE + sequence * BLOCK_TABLE_STRIDE + page)
            keys_ptr = (
                KC + physical * NUM_KV_HEADS * BLOCK_SIZE * HEAD_DIM
                + kv_head * BLOCK_SIZE * HEAD_DIM
                + offsets[:, None] * HEAD_DIM
                + dims[None, :]
            )
            values_ptr = (
                VC + physical * NUM_KV_HEADS * BLOCK_SIZE * HEAD_DIM
                + kv_head * BLOCK_SIZE * HEAD_DIM
                + offsets[:, None] * HEAD_DIM
                + dims[None, :]
            )
            valid_tokens = page * BLOCK_SIZE + offsets < context
            valid = valid_tokens[:, None] & (dims[None, :] < HEAD_DIM)
            keys = tl.load(keys_ptr, valid, other=0).to(tl.float32)
            values = tl.load(values_ptr, valid, other=0).to(tl.float32)
            scores = tl.sum(keys * q[None, :], axis=1) * SCALE
            scores = tl.where(valid_tokens, scores, -float("inf"))
            page_max = tl.max(scores, axis=0)
            page_weights = tl.exp(scores - page_max)
            page_weights = tl.where(valid_tokens, page_weights, 0.0)
            next_max = tl.maximum(running_max, page_max)
            old_scale = tl.exp(running_max - next_max)
            page_scale = tl.exp(page_max - next_max)
            running_value = running_value * old_scale + tl.sum(
                values * (page_weights * page_scale)[:, None], axis=0
            )
            running_sum = running_sum * old_scale + tl.sum(page_weights, axis=0) * page_scale
            running_max = next_max
        output = running_value / running_sum
        tl.store(OUT + (sequence * NUM_HEADS + head) * HEAD_DIM + dims, output, dims < HEAD_DIM)


def batched_paged_decode_attention(
    queries: Tensor, key_cache: Tensor, value_cache: Tensor,
    block_tables: list[list[int]], context_lengths: list[int],
    num_kv_heads: int, block_size: int,
) -> Tensor:
    """Decode one token per sequence, with a single CUDA kernel launch."""
    if queries.ndim != 3 or len(block_tables) != queries.shape[0] or len(context_lengths) != queries.shape[0]:
        raise ValueError("queries, block tables and context lengths must have matching batch dimensions")
    if queries.shape[0] == 0:
        return torch.empty_like(queries)
    num_heads, head_dim = queries.shape[1:]
    if num_kv_heads <= 0 or num_heads % num_kv_heads or block_size <= 0:
        raise ValueError("invalid attention head count or block size")
    for table, context in zip(block_tables, context_lengths):
        if context <= 0 or len(table) < (context + block_size - 1) // block_size:
            raise ValueError("each sequence requires a non-empty cache and a complete block table")
    if triton is not None and queries.is_cuda:
        width = max(len(table) for table in block_tables)
        tables = torch.tensor([table + [0] * (width - len(table)) for table in block_tables], device=queries.device, dtype=torch.int32)
        lengths = torch.tensor(context_lengths, device=queries.device, dtype=torch.int32)
        queries = queries.contiguous()
        output = torch.empty_like(queries)
        _paged_decode_kernel[(len(block_tables), num_heads)](
            queries, key_cache, value_cache, tables, lengths, output,
            num_kv_heads, num_heads, block_size, head_dim,
            triton.next_power_of_2(head_dim), width, 1.0 / math.sqrt(head_dim),
        )
        return output
    return torch.stack([
        _paged_decode_torch(query, key_cache, value_cache, table, context, num_kv_heads, block_size)
        for query, table, context in zip(queries, block_tables, context_lengths)
    ])


def paged_decode_attention(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: list[int],
    context_length: int,
    num_kv_heads: int,
    block_size: int,
) -> Tensor:
    if context_length <= 0 or not block_table:
        raise ValueError("decode attention requires a non-empty cache context")
    num_heads, head_dim = query.shape
    required = (context_length + block_size - 1) // block_size
    if required > len(block_table):
        raise RuntimeError("block table is too short for decode attention")
    if num_heads % num_kv_heads:
        raise ValueError("query head count must be divisible by KV head count")

    return batched_paged_decode_attention(query.unsqueeze(0), key_cache, value_cache,
                                          [block_table], [context_length], num_kv_heads, block_size)[0]


def _paged_decode_torch(query, key_cache, value_cache, block_table, context_length, num_kv_heads, block_size):
    num_heads, head_dim = query.shape
    required = (context_length + block_size - 1) // block_size

    block_ids = torch.tensor(block_table[:required], device=query.device, dtype=torch.long)
    keys = key_cache[block_ids].permute(1, 0, 2, 3).reshape(
        num_kv_heads, required * block_size, head_dim
    )[:, :context_length]
    values = value_cache[block_ids].permute(1, 0, 2, 3).reshape(
        num_kv_heads, required * block_size, head_dim
    )[:, :context_length]
    groups = num_heads // num_kv_heads
    keys = keys.repeat_interleave(groups, dim=0)
    values = values.repeat_interleave(groups, dim=0)
    scores = torch.einsum("hd,hld->hl", query.float(), keys.float()) / math.sqrt(head_dim)
    probabilities = torch.softmax(scores, dim=-1).to(values.dtype)
    return torch.einsum("hl,hld->hd", probabilities, values)
