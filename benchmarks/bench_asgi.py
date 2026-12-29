"""Measure the API in-process; no network transport is included."""
import argparse
import asyncio
import json
import statistics
import time

import httpx

from nanovllm.config import EngineConfig
from nanovllm.engine.llm_engine import AsyncLLMEngine, LLMEngine
from nanovllm.server.api_server import create_app


async def benchmark(args):
    engine = LLMEngine(EngineConfig(model=args.model, max_num_seqs=max(args.concurrency),
                                    max_batch_tokens=128, max_model_len=256))
    app = create_app(AsyncLLMEngine(engine))
    payload = {"model": args.model, "messages": [{"role": "user", "content": args.prompt}],
               "temperature": 0, "max_tokens": args.max_tokens}
    results = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://test", timeout=300) as client:
        warmup = await client.post('/v1/chat/completions', json=payload)
        warmup.raise_for_status()
        for concurrency in args.concurrency:
            semaphore = asyncio.Semaphore(concurrency)
            async def request():
                async with semaphore:
                    start = time.perf_counter()
                    response = await client.post('/v1/chat/completions', json=payload)
                    response.raise_for_status()
                    return time.perf_counter() - start, response.json()['usage']['completion_tokens']
            start = time.perf_counter()
            samples = await asyncio.gather(*(request() for _ in range(args.requests)))
            elapsed = time.perf_counter() - start
            count = sum(tokens for _, tokens in samples)
            result = {"concurrency": concurrency, "requests": args.requests,
                      "elapsed_seconds": elapsed, "output_tokens": count,
                      "output_tokens_per_second": count / elapsed,
                      "mean_latency_seconds": statistics.mean(latency for latency, _ in samples)}
            print(json.dumps(result), flush=True)
            results.append(result)
    if engine.block_manager.num_used_blocks:
        raise RuntimeError("KV blocks remained allocated after the benchmark")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', default='Explain paged attention briefly.')
    parser.add_argument('--max-tokens', type=int, default=16)
    parser.add_argument('--requests', type=int, default=8)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 4, 8])
    args = parser.parse_args()
    if args.requests < 1 or args.max_tokens < 1 or any(n < 1 for n in args.concurrency):
        parser.error('requests, max-tokens and concurrency must be positive')
    asyncio.run(benchmark(args))


if __name__ == '__main__':
    main()
