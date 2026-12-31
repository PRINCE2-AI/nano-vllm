from __future__ import annotations

import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from nanovllm.engine.kv_cache import PagedKVCache
    from nanovllm.engine.types import ModelInput
    from nanovllm.model.qwen2 import Qwen2ForCausalLM


@unittest.skipIf(torch is None, "PyTorch is required for model tests")
class QwenModelTests(unittest.TestCase):
    def test_rope_theta_reads_new_config_field(self) -> None:
        from nanovllm.model.qwen2 import Qwen2Dimensions
        config = SimpleNamespace(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, vocab_size=32, rms_norm_eps=1e-6,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0})
        self.assertEqual(Qwen2Dimensions.from_config(config).rope_theta, 1_000_000.0)
        config.rope_parameters["rope_type"] = "unsupported"
        with self.assertRaises(ValueError):
            Qwen2Dimensions.from_config(config)

    def test_prefill_attention_does_not_overflow_before_scaling(self) -> None:
        attention = self.model.model.layers[0].self_attn
        query = torch.full((1, 4, 4), 200.0, dtype=torch.float16)
        keys = torch.full((2, 1, 4), 200.0, dtype=torch.float16)
        values = torch.ones_like(keys)
        actual = attention.attend_prefill(query, keys, values, 0)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, torch.ones_like(actual))

    def test_tied_checkpoint_loads_one_shared_tensor(self) -> None:
        import tempfile
        from pathlib import Path
        from safetensors.torch import save_file
        from nanovllm.model.weight_loader import load_safetensors_weights

        self.model.lm_head.weight = self.model.model.embed_tokens.weight
        state = {k: v.clone().contiguous() for k, v in self.model.state_dict().items() if k != "lm_head.weight"}
        with tempfile.TemporaryDirectory() as directory:
            save_file(state, str(Path(directory) / "model.safetensors"))
            load_safetensors_weights(self.model, directory)
        self.assertIs(self.model.lm_head.weight, self.model.model.embed_tokens.weight)

    def setUp(self) -> None:
        torch.manual_seed(7)
        config = SimpleNamespace(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=32,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            attention_bias=True,
        )
        self.model = Qwen2ForCausalLM(config).eval()

    def make_cache(self) -> PagedKVCache:
        return PagedKVCache(
            2, 4, 2, 2, 4, device=torch.device("cpu"), dtype=torch.float32
        )

    def test_batched_mixed_prefill_and_decode_matches_individual_execution(self) -> None:
        batch_cache = PagedKVCache(2, 8, 2, 2, 4, device=torch.device("cpu"), dtype=torch.float32)
        single_cache = PagedKVCache(2, 8, 2, 2, 4, device=torch.device("cpu"), dtype=torch.float32)
        stages = [
            [ModelInput(1, [1, 2], [0, 1, 2], True, 0), ModelInput(2, [6], [3, 4, 5], True, 0)],
            [ModelInput(1, [3], [0, 1, 2], False, 2), ModelInput(2, [7, 8], [3, 4, 5], True, 1)],
            [ModelInput(2, [9], [3, 4, 5], False, 3), ModelInput(1, [4], [0, 1, 2], False, 3)],
        ]
        with torch.inference_mode():
            for inputs in stages:
                actual = self.model(inputs, batch_cache)
                expected = [self.model([item], single_cache)[0] for item in inputs]
                for batched, individual in zip(actual, expected):
                    torch.testing.assert_close(batched, individual, atol=1e-5, rtol=1e-5)
            self.assertEqual(self.model([], batch_cache), [])

    def test_batched_prefill_with_equal_and_mixed_chunk_lengths(self) -> None:
        batch_cache = PagedKVCache(2, 12, 2, 2, 4, device=torch.device('cpu'), dtype=torch.float32)
        single_cache = PagedKVCache(2, 12, 2, 2, 4, device=torch.device('cpu'), dtype=torch.float32)
        stages = [
            [ModelInput(1, [1, 2], [0, 1, 2], True, 0),
             ModelInput(2, [6, 7], [3, 4, 5], True, 0),
             ModelInput(3, [10], [6, 7, 8], True, 0)],
            [ModelInput(1, [3, 4], [0, 1, 2], True, 2),
             ModelInput(2, [8, 9], [3, 4, 5], True, 2),
             ModelInput(3, [11, 12], [6, 7, 8], True, 1)],
            [ModelInput(1, [5], [0, 1, 2], False, 4),
             ModelInput(2, [10], [3, 4, 5], False, 4),
             ModelInput(3, [13], [6, 7, 8], False, 3)],
        ]
        with torch.inference_mode():
            for inputs in stages:
                batched = self.model(inputs, batch_cache)
                individual = [self.model([item], single_cache)[0] for item in inputs]
                for actual, expected in zip(batched, individual):
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_chunked_prefill_and_paged_decode_match_full_attention(self) -> None:
        with torch.inference_mode():
            full_cache = self.make_cache()
            full = self.model(
                [ModelInput(1, [1, 2, 3, 4, 5], [0, 1, 2], True, 0)],
                full_cache,
            )[0]

            chunked_cache = self.make_cache()
            first = self.model(
                [ModelInput(2, [1, 2], [0, 1, 2], True, 0)],
                chunked_cache,
            )
            self.assertEqual(len(first), 1)
            self.model(
                [ModelInput(2, [3, 4], [0, 1, 2], True, 2)],
                chunked_cache,
            )
            decoded = self.model(
                [ModelInput(2, [5], [0, 1, 2], False, 4)],
                chunked_cache,
            )[0]
        torch.testing.assert_close(decoded, full, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()

