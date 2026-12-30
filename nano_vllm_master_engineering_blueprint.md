# Historical engineering blueprint

This document records the original design goals. The implemented project is an
experimental learning engine, not a production-grade serving system. Refer to
README.md for implemented features, supported models, measured results and
current limitations; future-oriented claims below are not completion claims.

# nano-vLLM: A Production-Grade LLM Inference Engine from Scratch

## 1. Project Overview & Design Philosophy

**nano-vLLM** is a clean, modular, ~1,200–1,500 LOC LLM inference engine built from scratch in **PyTorch and OpenAI Triton**, designed to run on **Kaggle Free Tier GPUs (1x or 2x NVIDIA T4)**.

Unlike wrapper projects, `nano-vLLM` implements the core systems breakthroughs of modern serving engines (vLLM / Sarathi-Serve / SGLang):
* **PagedAttention:** Non-contiguous KV-cache memory management with zero external fragmentation.
* **Continuous Batching + Chunked Prefill:** Iteration-level scheduling with strict token and sequence budgets (`max_batch_tokens`, `max_num_seqs`).
* **Custom Triton Kernels:** Fused GPU kernels (RMSNorm & Paged Decode Attention) to minimize memory bandwidth bottlenecks.
* **Extensible by Design:** Includes reference-counted KV blocks and a sampler hook so **AgentServe** (Radix Tree KV-sharing + FSM Constrained Decoding) can be plugged in directly as Phase 2.

---

## 2. Target Hardware & Tech Stack

* **Compute:** Kaggle Free Tier — `NVIDIA T4` (15GB VRAM, Turing `sm_75`, 320 GB/s memory bandwidth).
  * *Hardware Constraint:* T4 does **not** support `bfloat16` or FlashAttention-2 natively. All tensors and kernels must use `torch.float16` (FP16).
* **Target Model:** `Qwen/Qwen2.5-1.5B-Instruct` (or `meta-llama/Llama-3.2-1B-Instruct`) — uses Grouped Query Attention (GQA), RoPE, SwiGLU, and RMSNorm.
* **Core Stack:** Python 3.10+, PyTorch 2.x, OpenAI Triton, Hugging Face `transformers` (only for tokenizer & loading raw safetensors weights), `FastAPI` + `uvicorn` (OpenAI-compatible SSE API), `pytest`.

---

## 3. System Architecture

```text
                       [Incoming Requests (FastAPI SSE / CLI)]
                                          │
                                          ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                           AsyncLLMEngine (Control Loop)                      │
├──────────────────────────────┬───────────────────────────────────────────────┤
│   Scheduler                  │   BlockManager (PagedAttention)               │
│   - Waiting / Running Queues │   - Physical KV Block Pool (Free List)        │
│   - Chunked Prefill Budget   │   - Logical -> Physical Block Tables          │
│   - Preemption (Recompute)   │   - Ref Counting (Ready for Radix/CoW)        │
└──────────────┬───────────────┴──────────────────────┬────────────────────────┘
               │ (Scheduled Batch + Block Tables)     │ (Slot Mapping)
               ▼                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                           ModelRunner (GPU Execution)                        │
│   - Custom Qwen2.5 Forward Pass (No HF model.generate())                     │
│   - Prefill Attention (PyTorch SDPA / Flash) + KV-Cache Write Kernel         │
│   - Decode Attention (Custom Triton PagedAttention Kernel)                   │
│   - Custom Triton Fused RMSNorm                                              │
└─────────────────────────────────────────┬────────────────────────────────────┘
                                          │ (Logits)
                                          ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                   Sampler (Temperature, Top-K, Top-P, Greedy)                │
│                   + LogitProcessor Hook (Future FSM Masking)                 │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Complete Repository Structure

```text
nano-vllm/
├── nanovllm/
│   ├── __init__.py
│   ├── config.py                # EngineConfig (block_size, max_batch_tokens, max_num_seqs)
│   ├── sequence.py              # Sequence & SamplingParams state machines
│   ├── core/
│   │   ├── block_manager.py     # PhysicalBlock, BlockTable, Paged KV allocator
│   │   └── scheduler.py         # Continuous batching + Chunked prefill + Preemption
│   ├── kernels/
│   │   ├── rmsnorm.py           # Custom Triton Fused RMSNorm kernel
│   │   ├── kv_cache_ops.py      # Triton kernel to write K/V into paged blocks
│   │   └── paged_attention.py   # Custom Triton Paged Decode Attention kernel
│   ├── model/
│   │   ├── qwen2.py             # Clean PyTorch Qwen2.5 architecture (GQA, RoPE, SwiGLU)
│   │   └── weight_loader.py     # Loads HuggingFace safetensors into custom model
│   ├── engine/
│   │   ├── model_runner.py      # Prepares input tensors, slot_mapping, block_tables
│   │   ├── sampler.py           # Vectorized sampling + LogitProcessor hook
│   │   └── llm_engine.py        # Main step() loop & AsyncLLMEngine wrapper
│   └── server/
│       └── api_server.py        # FastAPI OpenAI-compatible /v1/chat/completions (SSE)
├── benchmarks/
│   ├── bench_hf_baseline.py     # HuggingFace model.generate() baseline
│   ├── bench_nanovllm.py        # Concurrency benchmark (1, 4, 8, 16, 32 users)
│   ├── bench_kernels.py         # Triton vs. PyTorch eager microbenchmarks (GB/s)
│   └── plot_results.py          # Generates Pareto & Roofline charts
├── tests/
│   ├── test_block_manager.py    # Allocation, freeing, ref-counting, OOM edge cases
│   ├── test_scheduler.py        # Chunked prefill math, token/seq limits, preemption
│   ├── test_kernels.py          # torch.allclose numerical parity for Triton kernels
│   └── test_e2e_parity.py       # Greedy output exact match vs. HuggingFace
├── requirements.txt
└── README.md
```

---

## 5. Deep-Dive Module Specifications

### Module 1: `sequence.py` (Request State Machine)
Tracks the lifecycle of every prompt:
* **States:** `WAITING` $\rightarrow$ `RUNNING` $\rightarrow$ `FINISHED` (or `PREEMPTED` $\rightarrow$ `WAITING`).
* **Key Fields:** `seq_id`, `prompt_token_ids`, `output_token_ids`, `num_computed_tokens` (critical for tracking chunked prefill progress), `sampling_params`.

### Module 2: `block_manager.py` (PagedAttention Allocator)
Eliminates KV-cache fragmentation by dividing GPU KV memory into fixed-size blocks (e.g., `block_size = 16` tokens).
* **KV Cache Tensor Shape (per layer):**
  $$\text{Key Cache: } [\text{num\_blocks}, \text{num\_kv\_heads}, \text{block\_size}, \text{head\_dim}]$$
  $$\text{Value Cache: } [\text{num\_blocks}, \text{num\_kv\_heads}, \text{block\_size}, \text{head\_dim}]$$
* **Memory Budget Calculation:**
  $$\text{Bytes per Block} = 2 \times \text{num\_layers} \times \text{num\_kv\_heads} \times \text{block\_size} \times \text{head\_dim} \times 2\text{ bytes (FP16)}$$
  $$\text{Total Blocks} = \left\lfloor \frac{\text{Available VRAM} \times \text{gpu\_memory\_utilization}}{\text{Bytes per Block}} \right\rfloor$$
* **Reference Counting (`ref_count`):** Every physical block stores a `ref_count`. When a sequence finishes, `ref_count` decrements; only when `ref_count == 0` is the block returned to the free list. *(This directly enables Copy-on-Write prefix sharing for `AgentServe` later).*

### Module 3: `scheduler.py` (Continuous Batching + Chunked Prefill)
Enforces two strict budgets on every forward pass `step()`:
1. `max_num_seqs` (e.g., 64 active sequences)
2. `max_batch_tokens` (e.g., 512 or 1024 tokens per step)

**Scheduling Algorithm per Step:**
1. **Prioritize Running Decodes:** Each decoding sequence requires `1` token from the token budget. If a sequence needs a new KV block and none are free, **preempt** the lowest-priority running sequence (free its blocks and push it back to `WAITING`).
2. **Admit / Chunk Prefills:** Use the remaining token budget (`remaining_tokens = max_batch_tokens - decode_tokens`) to process `WAITING` prompts.
   * If a prompt has 2,000 tokens and `remaining_tokens = 412`, schedule only a **412-token chunk** (`num_computed_tokens += 412`).
   * Allocate only the physical KV blocks needed for the scheduled chunk.

### Module 4: `model/qwen2.py` & `weight_loader.py`
* Implement a clean, minimal PyTorch version of `Qwen2.5` (Embedding $\rightarrow$ $N \times$ DecoderLayer $\rightarrow$ Final RMSNorm $\rightarrow$ LM Head).
* **No `DynamicCache`:** Instead of concatenating tensors (`torch.cat`), each attention layer writes new K/V vectors directly into the pre-allocated paged KV-cache using `slot_mapping`.
* **Weight Loader:** Map Hugging Face `safetensors` keys directly into your model's `state_dict` and verify 100% weight loading with zero missing keys.

### Module 5: Custom OpenAI Triton Kernels (`kernels/`)
1. **Fused RMSNorm (`rmsnorm.py`):**
   $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot w$$
   Fuses squaring, mean reduction, rsqrt, and weight multiplication into a single GPU kernel pass (eliminating intermediate HBM reads/writes).
2. **Paged KV-Cache Write (`kv_cache_ops.py`):**
   Takes newly computed `K, V` of shape `[num_tokens, num_kv_heads, head_dim]` and scatters them into the physical block pool using `slot_mapping[token_idx]`.
3. **Paged Decode Attention (`paged_attention.py`):**
   For each decoding sequence, reads its `block_table`, loops over physical KV blocks in SRAM, computes online-softmax attention scores ($q \cdot K^T / \sqrt{d_k}$), and accumulates weighted values without ever materializing a contiguous KV tensor.

### Module 6: `sampler.py` & `api_server.py`
* **Sampler:** Vectorized GPU sampling supporting `temperature`, `top_k`, `top_p`, and greedy decoding (`temperature=0.0`). Include an optional `logit_processors: List[Callable]` hook (this is where `AgentServe` will later inject FSM JSON masking).
* **FastAPI Server:** Expose `/v1/chat/completions` with Server-Sent Events (SSE) streaming and `/metrics` for live KV-cache utilization and throughput monitoring.

---

## 6. Week-by-Week Execution Roadmap (Kaggle T4)

### Week 1: Core Engine & Exact HF Parity
* **Day 1–2:** Implement `config.py`, `sequence.py`, and `model/qwen2.py` + `weight_loader.py`.
* **Day 3:** Verify **exact greedy output parity** (`test_e2e_parity.py`) against HuggingFace `Qwen2.5-1.5B-Instruct` on a single prompt (no paging yet).
* **Day 4–5:** Implement `block_manager.py` and `kv_cache_ops.py`. Integrate paged KV-cache into `qwen2.py` and re-verify exact numerical parity.

### Week 2: Scheduler & Custom Triton Kernels
* **Day 6–7:** Implement `scheduler.py` (Continuous Batching + Chunked Prefill + Preemption) and write thorough `pytest` unit tests (`test_scheduler.py`, `test_block_manager.py`).
* **Day 8–9:** Write custom Triton **Fused RMSNorm** and **Paged Decode Attention** kernels. Verify numerical accuracy (`torch.allclose(atol=1e-2, rtol=1e-2)`) against PyTorch reference.
* **Day 10:** Microbenchmark Triton kernels vs. PyTorch eager mode and measure achieved memory bandwidth (GB/s vs. T4's 320 GB/s peak).

### Week 3: Engine Loop, Benchmarks & Polish
* **Day 11–12:** Build `llm_engine.py`, `sampler.py`, and FastAPI SSE server (`api_server.py`).
* **Day 13:** Run end-to-end Kaggle T4 benchmarks: **HuggingFace `model.generate()` vs. `nano-vLLM`** across concurrency levels **1, 4, 8, 16, and 32**.
* **Day 14:** Generate charts, write a crisp `README.md` with architecture diagrams and benchmark tables, and push to GitHub with CI (`pytest`).

---

## 7. Testing & Verification Strategy

An inference engine is useless if it hallucinates due to a silent indexing bug. Enforce 4 test suites:
1. **Unit Tests (`pytest`):** Block allocation/freeing, OOM preemption, chunked prefill token-budget math.
2. **Kernel Parity Tests:** Compare Triton RMSNorm and PagedAttention outputs against naive PyTorch FP32/FP16 implementations across edge-case sequence lengths (e.g., 1, 15, 16, 17, 129 tokens).
3. **End-to-End Greedy Parity:** Given `temperature=0.0`, `nano-vLLM` must generate the **exact same token IDs** as HuggingFace `transformers` for both single and batched/chunked prompts.
4. **Memory Leak Stress Test:** Run 100 sequential and concurrent requests and assert `free_blocks == total_blocks` after completion.

---

## 8. Benchmarking Plan (For GitHub README)

Measure and plot the following on Kaggle 1x T4 (`Qwen2.5-1.5B-Instruct`, FP16):

| Benchmark | What It Proves |
| :--- | :--- |
| **Throughput vs. Concurrency (1 to 32)** | Shows `nano-vLLM` scaling linearly via continuous batching while HF OOMs or stalls. |
| **Chunked Prefill Latency Stability** | Inject a 2,048-token prompt while 16 users are decoding; show p99 TPOT stays flat compared to non-chunked prefill. |
| **Triton Kernel Bandwidth (GB/s)** | Shows Fused RMSNorm & PagedAttention speedup over PyTorch eager mode. |
| **Peak VRAM Utilization** | Demonstrates zero fragmentation and higher max batch size vs. static KV allocation. |

---

## 9. How `AgentServe` (Phase 2) Plugs Into `nano-vLLM`

Once `nano-vLLM` is complete, you will only need to add **2 modules** to build `AgentServe`:
1. **Upgrade `block_manager.py` $\rightarrow$ `radix_cache.py`:** Hash completed KV blocks by token prefix and store them in a Radix Tree using the `ref_count` field you already built.
2. **Add `fsm_decoder.py` $\rightarrow$ `sampler.py`:** Pass a pre-compiled JSON Schema FSM into `sampler.py`'s `logit_processors` hook to mask invalid tokens in $<0.5\text{ ms}$.
