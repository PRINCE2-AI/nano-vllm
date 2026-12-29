import argparse
import json
import time

import torch

from nanovllm.kernels.rmsnorm import rms_norm


def benchmark(function, device: torch.device, iterations: int) -> float:
    for _ in range(10):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(iterations):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - started) / iterations


def main() -> None:
    parser = argparse.ArgumentParser(description="RMSNorm Triton/PyTorch microbenchmark")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if min(args.rows, args.width, args.iterations) <= 0:
        parser.error("rows, width, and iterations must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Kernel benchmarking requires a CUDA-enabled PyTorch device")
    device = torch.device("cuda")
    values = torch.randn(args.rows, args.width, device=device, dtype=torch.float16)
    weight = torch.randn(args.width, device=device, dtype=torch.float16)
    reference = values * torch.rsqrt(values.float().pow(2).mean(-1, keepdim=True) + 1e-6) * weight
    actual = rms_norm(values, weight, 1e-6)
    torch.testing.assert_close(actual.float(), reference.float(), atol=1e-2, rtol=1e-2)
    elapsed = benchmark(lambda: rms_norm(values, weight, 1e-6), device, args.iterations)
    bytes_moved = 2 * values.numel() * values.element_size() + weight.numel() * weight.element_size()
    result = {
        "kernel": "rms_norm",
        "rows": args.rows,
        "width": args.width,
        "latency_seconds": elapsed,
        "effective_gb_per_second": bytes_moved / elapsed / 1e9,
        "device": torch.cuda.get_device_name(device),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
