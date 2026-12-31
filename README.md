# nano-vLLM

From-scratch Qwen2/2.5 paged-KV inference engine with Triton kernels and an
OpenAI-compatible SSE server. This is an independent experimental project, not
a fork of `GeeeekExplorer/nano-vllm`.

A compact inference engine built around fixed-size KV-cache blocks, chunked
prefill, continuous batching, and a small Qwen2-compatible model. It is intended
as a learning project and an experimentation baseline, not a production serving
replacement.

See the [illustrated demo](docs/demo.md) for an example response, request flow,
and measured GPU comparison.

The project code is available under the [MIT License](LICENSE). Model weights
and third-party dependencies have their own license terms.

## Features

- Qwen2/Qwen2.5-style decoder-only model implementation with safetensors loading.
- Fixed-size, reference-counted paged KV cache and copy-on-write block support.
- Iteration-level scheduling, chunked prefill, token/sequence budgets, and
  recompute preemption.
- Greedy, temperature, top-k, top-p sampling and a logits-processor extension
  point.
- RMSNorm, KV-cache write, and paged decode-attention Triton kernels with
  PyTorch fallbacks.
- Async OpenAI-compatible chat-completions API, SSE output, and cache metrics.
- Unit tests, opt-in GPU/Hugging Face parity tests, and benchmark scripts.

Accelerated execution targets CUDA/Turing-class (sm_75) or newer hardware.
Triton is optional and its kernels target Linux/CUDA; Windows uses the PyTorch
fallback paths.

## Setup

Use Python 3.10 or later. Install a PyTorch build suitable for your CUDA runtime
first, then install the project dependencies:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Install Triton on supported Linux/CUDA environments with `pip install .[triton]`.
Load a Hugging Face model ID or local checkpoint:

```powershell
python -m nanovllm.server.api_server --model Qwen/Qwen2.5-1.5B-Instruct
```

The API is served at `http://127.0.0.1:8000`. OpenAI-style requests use
`POST /v1/chat/completions`; `/v1/models` lists the loaded model and `/metrics`
reports KV-cache use and active sequences.

For example, from another terminal:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","messages":[{"role":"user","content":"Explain paged attention briefly."}],"max_tokens":64,"temperature":0}'
```

On Windows PowerShell, use `curl.exe` or `Invoke-RestMethod` instead of the
PowerShell `curl` alias. Set `"stream": true` for server-sent events.

```mermaid
flowchart LR
    A[Chat request] --> B[Tokenizer and async API]
    B --> C[Continuous scheduler]
    C --> D[Qwen2 model]
    D <--> E[Paged KV cache]
    D --> F[Sampler]
    F --> B
```

For T4-class 15 GB GPUs, start with a short `--max-model-len`,
`--max-num-seqs`, and `--max-batch-tokens`, then increase them after measuring
available memory. KV-cache capacity is derived from free GPU memory after the
weights are loaded.

## Tests

Core scheduling and KV-block tests run on CPU without PyTorch:

```powershell
python -m unittest discover -s tests -v
```

The GPU/Hugging Face greedy parity test needs a local or cached model and CUDA:

```powershell
$env:NANOVLLM_TEST_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
python -m unittest tests.test_e2e_parity -v
```

## Benchmarks

With the API running, measure concurrent requests:

```powershell
python benchmarks/bench_nanovllm.py --model Qwen/Qwen2.5-1.5B-Instruct
```

`bench_hf_baseline.py` measures a Hugging Face `generate()` baseline,
`bench_kernels.py` checks and times RMSNorm on CUDA, and `plot_results.py` plots
concurrency benchmark JSON. Install the optional plotting dependency with
`pip install .[benchmarks]`.

For an in-process ASGI concurrency measurement, install the project with
`pip install -e .[benchmarks]` and run
`python benchmarks/bench_asgi.py --model Qwen/Qwen2.5-1.5B-Instruct`.

`python benchmarks/compare_hf_batch.py` compares direct fixed-batch generation
with the same input tokens, precision, output length and greedy settings. It
reports individual repeated timings and whether generated tokens match; it is
not a network-server comparison. The clean `kaggle/nano_vllm_validation.ipynb`
uses the matching `kaggle/nano-vllm-source.zip` and verifies its files before
running tests. Attach that zip as a Kaggle dataset and enable Internet and GPU.

## Design and limitations

- KV blocks are fixed-size and addressed by per-sequence block tables.
- Prefill work is split to fit `max_batch_tokens`; decode steps consume one token
  per scheduled sequence.
- Preemption drops a sequence's cache and recomputes its known context when it
  is admitted again.
- Reference counting and copy-on-write support shared KV blocks, but the
  scheduler does not yet implement prefix/radix-cache admission.
- Model projections and MLPs batch tokens across scheduled sequences. Decode
  attention uses one batched CUDA kernel. Experimental prefill attention groups
  chunks with equal positions and lengths; cache writes and KV reads remain per
  sequence. The grouped prefill change has CPU tests but still needs GPU parity
  and performance validation; no speedup is claimed.
- Floating-point kernels do not guarantee bit-for-bit parity across
  implementations; validate generated-token parity and T4 memory limits on the
  actual target hardware.

## Initial T4 validation

On a Kaggle Tesla T4 using Qwen2.5-1.5B-Instruct and FP16, three short
prompts matched Hugging Face greedy output for eight tokens with chunked
prefill (four tokens per step). Repetition penalty was explicitly set to 1.0
on the reference. This is a small smoke test, not a general quality guarantee.

An in-process ASGI smoke test returned HTTP 200 for four concurrent requests
and one streaming request; all KV blocks were free afterwards. An initial
warm-run measurement used eight identical chat requests per concurrency,
16 output tokens each, and produced the following results:

| Concurrent requests | Output tokens/s | Mean request latency |
| --- | ---: | ---: |
| 1 | 25.21 | 0.635 s |
| 4 | 24.91 | 2.568 s |
| 8 | 25.15 | 5.072 s |

A second T4 run used 32 requests per concurrency, the same prompt and output
length, and a maximum of 32 scheduled sequences:

| Concurrent requests | Output tokens/s | Mean request latency |
| --- | ---: | ---: |
| 16 | 25.46 | 9.933 s |
| 32 | 25.35 | 18.645 s |

All requests completed successfully and no KV blocks remained in use. These
small single-run measurements are in-process tests, not network serving or a
production load test; the two tables use different request counts and settings.

A separate sequential Hugging Face `generate()` run with the same chat prompt,
model, precision and output length measured 28.71 output tokens/s and 0.557 s
mean latency. The Nano measurement includes in-process API overhead while the
Hugging Face measurement calls the model directly; neither includes network
overhead. These are single small runs, not a controlled performance comparison.
These measurements were taken before batched model projections were added.

The RMSNorm microbenchmark measured approximately 224 GB/s effective bandwidth
for 2048 rows of width 2048; this is not end-to-end throughput. Broader model
parity and long-duration stress testing, comparable network-serving baselines,
GPU memory profiling, and fully batched attention remain future work.

## Batched execution validation

After batching projection and MLP operations, a separate T4 run of the same
in-process workload (32 requests, 16 output tokens each) measured 110.99
output tokens/s at concurrency 16 and 119.98 at concurrency 32, with mean
request latencies of 2.265 s and 3.860 s respectively. All blocks were free
afterwards. The earlier runs measured 25.46 and 25.35 tokens/s; these are
single runs rather than a statistically controlled speed comparison.

For Qwen2.5-1.5B-Instruct, four-token greedy completions matched Hugging Face
for repetitive 512- and 1024-token contexts with 128-token prefill chunks.
Four different short chat prompts returned identical text when run serially
and concurrently. A separate in-process test completed 100 real-model requests
at up to 32 concurrency, matching their serial responses and freeing all KV
blocks. These checks do not establish correctness for every model or workload.

With batched decode attention, a later T4 fixed-batch comparison used identical
prompt tokens, FP16, greedy decoding, 16 output tokens, one warmup, and three
timed repeats per batch. Both engines generated matching tokens in these runs:

| Batch size | Nano output tokens/s | Transformers output tokens/s |
| --- | ---: | ---: |
| 1 | 24.46 | 28.55 |
| 4 | 79.97 | 117.17 |
| 8 | 126.99 | 229.87 |

This is direct generation, not a network-serving comparison. On the same T4,
an in-process ASGI run of 100 identical requests with 16 output tokens each
measured 109.78 output tokens/s at concurrency 8 and 182.22 at concurrency 32;
all KV blocks were released. The latest source also passed the GPU kernel test
suite and the short plus 512/1024-token Hugging Face parity smoke tests.

An earlier clean validation notebook was executed end to end on a T4, before
the HTTP benchmark reporting and additional test were added. Its 27-test suite
passed with the opt-in parity test skipped there; that parity
test then passed separately. Its 100-request in-process measurements were
23.37, 106.64 and 176.06 output tokens/s at concurrency 1, 8 and 32,
respectively. These are single-workload measurements, not production claims.

The same opt-in Hugging Face parity test also passed on T4 with
Qwen2.5-0.5B-Instruct. It covers a small set of prompts and the specific
512- and 1024-token context cases in the test, not all inputs.

A short T4 profiler sample of three warmed decode steps at batch size 8 found
matrix multiplication dominated GPU time (about 63% for `aten::mm`); the paged
decode kernel accounted for about 2%. Profiler event categories overlap, and
this short sample alone does not establish end-to-end bottlenecks.

## Local HTTP serving measurement

On a Kaggle T4, the actual Uvicorn server was started on localhost using
Qwen2.5-1.5B-Instruct in FP16. After a warmup request, the HTTP client sent 32
identical prompts per concurrency level with up to 16 output tokens each.
The client and server ran on the same machine:

| Concurrent requests | Output tokens/s | Mean latency | p99 latency |
| --- | ---: | ---: | ---: |
| 1 | 23.62 | 0.677 s | 0.720 s |
| 8 | 107.31 | 1.185 s | 1.392 s |
| 32 | 171.18 | 2.714 s | 2.972 s |

All requests completed and server metrics reported zero blocks in use. This
single localhost run uses a small sample (so the p99 is effectively the maximum)
and includes no external network or comparable HTTP baseline; it is not a
production load test.

A separate longer localhost run completed 500 identical requests at
concurrency 32, with 32 output tokens per request, in 73.26 seconds: 218.42
output tokens/s and 4.61 seconds mean latency. All KV blocks were free at the
end. This remains a single short, fixed-prompt test on one T4, rather than a
long-duration or external-network benchmark.

## Packed projection experiment

An exploratory T4 experiment combined attention Q/K/V and MLP gate/up weights
into larger matrices. For the same prompt, 16 tokens and three alternating
repeats, batch 1 measured 23.76 baseline vs 25.10 packed tokens/s; batch 8
measured 124.14 vs 129.09. However, generated tokens did **not** match for
either batch. The experiment also duplicates weights, increasing memory use.
It was not adopted; a speed gain with different output is not a validated
optimization. `benchmarks/experiment_packed_projections.py` reproduces the
approach with per-repeat comparisons, subject to hardware and memory limits.
