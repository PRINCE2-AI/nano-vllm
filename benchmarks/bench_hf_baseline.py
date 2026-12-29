import argparse
import json
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Hugging Face generate() baseline")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Explain paged attention in one paragraph.")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--output", default="benchmark-results/huggingface.json")
    args = parser.parse_args()
    if args.repetitions <= 0 or args.max_tokens <= 0:
        parser.error("repetitions and max-tokens must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()
    encoded = tokenizer(args.prompt, return_tensors="pt").to(device)
    timings = []
    generated_tokens = 0
    for _ in range(args.repetitions):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **encoded, do_sample=False, max_new_tokens=args.max_tokens
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append(time.perf_counter() - started)
        generated_tokens = int(output.shape[-1] - encoded["input_ids"].shape[-1])

    result = {
        "device": str(device),
        "repetitions": args.repetitions,
        "generated_tokens": generated_tokens,
        "mean_latency_seconds": statistics.mean(timings),
        "tokens_per_second": generated_tokens / statistics.mean(timings),
        "samples_seconds": timings,
    }
    print(json.dumps(result, indent=2))
    from pathlib import Path

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
