import argparse
import concurrent.futures
import json
import math
import statistics
import time
import urllib.request


def send_request(url: str, model: str, prompt: str, max_tokens: int) -> tuple[float, int]:
    request_body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=request_body,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
    elapsed = time.perf_counter() - started
    tokens = result["usage"]["completion_tokens"]
    return elapsed, tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent HTTP benchmark for nano-vLLM")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--warmup-requests", type=int, default=1)
    parser.add_argument("--prompt", default="Explain paged attention in one paragraph.")
    parser.add_argument("--output", default="benchmark-results/nanovllm.json")
    args = parser.parse_args()
    if args.requests <= 0 or args.max_tokens <= 0 or args.warmup_requests < 0 or any(value <= 0 for value in args.concurrency):
        parser.error("requests, max-tokens and concurrency must be positive; warmup must be non-negative")

    for _ in range(args.warmup_requests):
        send_request(args.url, args.model, args.prompt, args.max_tokens)

    results = []
    for workers in args.concurrency:
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(send_request, args.url, args.model, args.prompt, args.max_tokens)
                for _ in range(args.requests)
            ]
            samples = [future.result() for future in futures]
        total_time = time.perf_counter() - started
        latencies = [sample[0] for sample in samples]
        generated_tokens = sum(sample[1] for sample in samples)
        results.append(
            {
                "concurrency": workers,
                "requests": args.requests,
                "elapsed_seconds": total_time,
                "requests_per_second": args.requests / total_time,
                "output_tokens": generated_tokens,
                "tokens_per_second": generated_tokens / total_time,
                "mean_latency_seconds": statistics.mean(latencies),
                "median_latency_seconds": statistics.median(latencies),
                "p99_latency_seconds": sorted(latencies)[
                    max(0, math.ceil(0.99 * len(latencies)) - 1)
                ],
            }
        )
        print(json.dumps(results[-1]))

    from pathlib import Path

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
