import os
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from nanovllm.config import EngineConfig
    from nanovllm.engine.llm_engine import LLMEngine
    from nanovllm.sequence import SamplingParams


MODEL_ID = os.environ.get("NANOVLLM_TEST_MODEL")


@unittest.skipUnless(
    torch is not None and MODEL_ID and torch.cuda.is_available(),
    "Set NANOVLLM_TEST_MODEL and use a CUDA GPU to run model parity tests",
)
class EndToEndParityTests(unittest.TestCase):
    def test_greedy_tokens_match_huggingface(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        reference = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16
        ).to("cuda")
        reference.eval()
        engine = LLMEngine(
            EngineConfig(
                model=MODEL_ID,
                device="cuda",
                dtype="float16",
                max_num_seqs=1,
                max_batch_tokens=128,
                max_model_len=2048,
            )
        )
        for text in (
            "The capital of France is",
            "What is 17 plus 25?",
            "Explain why the sky is blue in one sentence.",
        ):
            with self.subTest(prompt=text):
                prompt = tokenizer.encode(text, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    expected = reference.generate(
                        prompt, do_sample=False, repetition_penalty=1.0, max_new_tokens=8
                    )
                actual_tokens = engine.generate(
                    prompt[0].tolist(), SamplingParams(temperature=0, max_tokens=8)
                )
                self.assertEqual(actual_tokens, expected[0, prompt.shape[-1] :].tolist())

        long_prompt = tokenizer.encode(
            "The quick brown fox jumps over the lazy dog. " * 200, return_tensors="pt"
        ).to("cuda")
        for length in (512, 1024):
            with self.subTest(context_tokens=length):
                prompt = long_prompt[:, :length]
                with torch.inference_mode():
                    expected = reference.generate(
                        prompt, do_sample=False, repetition_penalty=1.0, max_new_tokens=4
                    )
                actual = engine.generate(
                    prompt[0].tolist(), SamplingParams(temperature=0, max_tokens=4)
                )
                self.assertEqual(actual, expected[0, length:].tolist())


if __name__ == "__main__":
    unittest.main()
