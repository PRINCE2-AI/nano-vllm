"""Compare direct fixed-batch generation with identical tokens and settings.

This measures model/engine execution, not HTTP serving or an arrival-rate test.
"""
import argparse
import gc
import json
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanovllm.config import EngineConfig
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sequence import SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--prompt", default="Explain paged attention briefly.")
    args = parser.parse_args()
    if args.repeats < 1 or args.max_tokens < 1 or any(n < 1 for n in args.batch_sizes):
        parser.error("batch sizes, repeats, and max-tokens must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    tok = AutoTokenizer.from_pretrained(args.model)
    prompt = tok.encode(args.prompt)
    hf = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).cuda().eval()
    hf.generation_config.eos_token_id = None
    reference = {}
    for batch in args.batch_sizes:
        inputs = torch.tensor([prompt] * batch, device="cuda")
        def run_hf():
            with torch.inference_mode():
                return hf.generate(inputs, do_sample=False, repetition_penalty=1.0,
                                   max_new_tokens=args.max_tokens, min_new_tokens=args.max_tokens)
        run_hf()
        times = []
        for _ in range(args.repeats):
            torch.cuda.synchronize(); start = time.perf_counter()
            out = run_hf(); torch.cuda.synchronize(); times.append(time.perf_counter() - start)
        reference[batch] = out[:, len(prompt):].tolist()
        print(json.dumps({"engine": "transformers", "batch_size": batch,
                          "output_tokens_per_second": batch * args.max_tokens / statistics.mean(times),
                          "seconds": times}), flush=True)
    del hf, inputs, out
    gc.collect(); torch.cuda.empty_cache()
    engine = LLMEngine(EngineConfig(model=args.model, device="cuda", dtype="float16",
                                  max_num_seqs=max(args.batch_sizes), max_batch_tokens=128,
                                  max_model_len=max(256, len(prompt) + args.max_tokens)))
    for batch in args.batch_sizes:
        def run_nano():
            seqs = [engine.add_request(prompt, SamplingParams(temperature=0, max_tokens=args.max_tokens)) for _ in range(batch)]
            while not all(seq.is_finished for seq in seqs):
                engine.step()
            return [seq.output_token_ids for seq in seqs]
        run_nano()
        times = []
        for _ in range(args.repeats):
            torch.cuda.synchronize(); start = time.perf_counter()
            out = run_nano(); torch.cuda.synchronize(); times.append(time.perf_counter() - start)
        print(json.dumps({"engine": "nano-vllm", "batch_size": batch,
                          "output_tokens_per_second": batch * args.max_tokens / statistics.mean(times),
                          "seconds": times, "matches_hf": out == reference[batch]}), flush=True)
        if engine.block_manager.num_used_blocks:
            raise RuntimeError("KV blocks were not released")


if __name__ == "__main__":
    main()
