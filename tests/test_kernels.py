import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from nanovllm.engine.kv_cache import PagedKVCache
    from nanovllm.kernels.paged_attention import paged_decode_attention, batched_paged_decode_attention
    from nanovllm.kernels.rmsnorm import rms_norm


@unittest.skipIf(torch is None, "PyTorch is required for kernel tests")
class KernelTests(unittest.TestCase):
    def check_mixed_batch(self, device):
        torch.manual_seed(123)
        dtype = torch.float16 if device == "cuda" else torch.float32
        keys = torch.randn(8, 2, 16, 32, device=device, dtype=dtype)
        values = torch.randn_like(keys)
        queries = torch.randn(4, 4, 32, device=device, dtype=dtype)
        tables = [[7], [2], [5, 1], [0, 4, 6]]
        lengths = [1, 16, 17, 33]
        actual = batched_paged_decode_attention(queries, keys, values, tables, lengths, 2, 16)
        for index, (table, length) in enumerate(zip(tables, lengths)):
            k = keys[table].permute(1, 0, 2, 3).reshape(2, -1, 32)[:, :length].repeat_interleave(2, 0).float()
            v = values[table].permute(1, 0, 2, 3).reshape(2, -1, 32)[:, :length].repeat_interleave(2, 0).float()
            expected = torch.einsum("hl,hld->hd", (torch.einsum("hd,hld->hl", queries[index].float(), k) / 32**0.5).softmax(-1), v)
            torch.testing.assert_close(actual[index].float(), expected, atol=1e-2, rtol=1e-2)

    def test_batched_paged_attention_mixed_lengths(self):
        self.check_mixed_batch("cpu")

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_cuda_batched_paged_attention_mixed_lengths(self):
        try:
            import triton
        except ImportError:
            self.skipTest("Triton required")
        self.check_mixed_batch("cuda")

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_cuda_rmsnorm_and_cache_write(self) -> None:
        try:
            import triton
        except ImportError:
            self.skipTest("Triton required")
        del triton
        torch.manual_seed(12)
        x = torch.randn(7, 128, device="cuda", dtype=torch.float16)
        weight = torch.randn(128, device="cuda", dtype=torch.float16)
        expected = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6) * weight.float()
        torch.testing.assert_close(rms_norm(x, weight, 1e-6).float(), expected, atol=1e-2, rtol=1e-2)
        cache = PagedKVCache(1, 3, 2, 16, 32, device=torch.device("cuda"), dtype=torch.float16)
        keys = torch.randn(17, 2, 32, device="cuda", dtype=torch.float16)
        values = torch.randn_like(keys)
        cache.write(0, [2, 0], 0, keys, values)
        actual_k, actual_v = cache.read_prefix(0, [2, 0], 17)
        torch.testing.assert_close(actual_k, keys.transpose(0, 1))
        torch.testing.assert_close(actual_v, values.transpose(0, 1))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_cuda_paged_attention_boundary_lengths(self) -> None:
        try:
            import triton
        except ImportError:
            self.skipTest("Triton required")
        del triton
        torch.manual_seed(4)
        for length in (1, 15, 16, 17, 129):
            with self.subTest(length=length):
                pages = (length + 15) // 16
                keys = torch.randn(pages, 2, 16, 32, device="cuda", dtype=torch.float16)
                values = torch.randn_like(keys)
                query = torch.randn(4, 32, device="cuda", dtype=torch.float16)
                table = list(reversed(range(pages)))
                actual = paged_decode_attention(query, keys, values, table, length, 2, 16)
                dense_k = keys[table].permute(1, 0, 2, 3).reshape(2, -1, 32)[:, :length].repeat_interleave(2, 0)
                dense_v = values[table].permute(1, 0, 2, 3).reshape(2, -1, 32)[:, :length].repeat_interleave(2, 0)
                scores = torch.einsum("hd,hld->hl", query.float(), dense_k.float()) / (32 ** 0.5)
                expected = torch.einsum("hl,hld->hd", scores.softmax(-1), dense_v.float())
                torch.testing.assert_close(actual.float(), expected, atol=1e-2, rtol=1e-2)

    def test_rmsnorm_matches_torch_reference(self) -> None:
        values = torch.randn(4, 17, dtype=torch.float32)
        weight = torch.randn(17, dtype=torch.float32)
        expected = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6) * weight
        torch.testing.assert_close(rms_norm(values, weight, 1e-6), expected)

    def test_paged_decode_matches_dense_attention(self) -> None:
        blocks, kv_heads, block_size, head_dim = 3, 2, 4, 8
        keys = torch.randn(blocks, kv_heads, block_size, head_dim)
        values = torch.randn_like(keys)
        table = [2, 0]
        context_length = 6
        query = torch.randn(4, head_dim)
        actual = paged_decode_attention(
            query, keys, values, table, context_length, kv_heads, block_size
        )
        dense_keys = keys[torch.tensor(table)].permute(1, 0, 2, 3).reshape(
            kv_heads, -1, head_dim
        )[:, :context_length]
        dense_values = values[torch.tensor(table)].permute(1, 0, 2, 3).reshape(
            kv_heads, -1, head_dim
        )[:, :context_length]
        dense_keys = dense_keys.repeat_interleave(2, dim=0)
        dense_values = dense_values.repeat_interleave(2, dim=0)
        scores = torch.einsum("hd,hld->hl", query, dense_keys) / head_dim**0.5
        expected = torch.einsum("hl,hld->hd", scores.softmax(-1), dense_values)
        torch.testing.assert_close(actual, expected)

    def test_kv_cache_writes_tokens_to_paged_slots(self) -> None:
        cache = PagedKVCache(
            1, 2, 1, 2, 3, device=torch.device("cpu"), dtype=torch.float32
        )
        keys = torch.arange(6, dtype=torch.float32).reshape(2, 1, 3)
        values = keys + 10
        cache.write(0, [1], 0, keys, values)
        actual_keys, actual_values = cache.read_prefix(0, [1], 2)
        torch.testing.assert_close(actual_keys[0], keys[:, 0])
        torch.testing.assert_close(actual_values[0], values[:, 0])


if __name__ == "__main__":
    unittest.main()
