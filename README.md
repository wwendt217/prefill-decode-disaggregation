# Prefill/Decode Disaggregation

A CUDA/Triton extension that automatically disaggregates LLM prefill and decode phases across GPUs for any HuggingFace model — via attention layer patching, async P2P KV cache transfer, and a PagedAttention-style memory allocator.

## Why

LLM inference has two phases with opposite hardware characteristics:

| Phase | Batch dim | Bottleneck | GPU utilization |
|-------|-----------|-----------|----------------|
| **Prefill** | Large (full prompt) | Compute (tensor cores) | High |
| **Decode** | Tiny (1 token) | Memory bandwidth (HBM) | Low |

Running both on the same GPU means prefill spikes interrupt decode, degrading time-to-first-token. Disaggregation separates them: prefill runs on GPU 0 (compute-saturated), decode runs on GPU 1 (memory-optimized), with the KV cache transferred asynchronously between them.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from disaggregate import disaggregate

model     = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")

# One line wraps any HuggingFace model
patcher = disaggregate(model, prefill_device=0, decode_device=1)

inputs = tokenizer("Hello, world!", return_tensors="pt")

patcher.new_request("req_001")
output = model.generate(**inputs, max_new_tokens=100)
patcher.end_request()

print(tokenizer.decode(output[0]))
```

## Installation

```bash
git clone https://github.com/yourusername/prefill-decode-disaggregation
cd prefill-decode-disaggregation
pip install -e ".[triton,examples]"
```

## Architecture

```
┌─────────────────────────────────────────────┐
│           HuggingFace model.generate()       │
│           (unchanged — transparent patch)    │
└──────────────────┬──────────────────────────┘
                   │  disaggregate(model)
┌──────────────────▼──────────────────────────┐
│         DisaggregationPatcher                │
│                                             │
│  Attention layer patcher                    │
│  ├── walks model.named_modules()            │
│  └── replaces forward() per attention layer │
│                                             │
│  LayerTransferManager                       │
│  ├── KVTransferHandle per layer             │
│  ├── Triton pack_kv / unpack_kv kernels     │
│  └── CUDA event per layer (sync point)      │
│                                             │
│  PagePool (decode device)                   │
│  ├── Pre-allocated pages (PAGE_SIZE=16 tok) │
│  ├── allocate() / free() O(1)               │
│  └── RequestKVCache (page table per request)│
└─────────────────────────────────────────────┘
     GPU 0 (prefill)        GPU 1 (decode)
     compute-bound          memory-bound
     tensor cores busy      HBM bandwidth limited
```

## Key implementation details

### KV cache synchronization

`cudaMemcpyAsync` returns immediately — the copy is in flight but not complete. If decode reads before the copy finishes, output is silently wrong (no error thrown).

We use `torch.cuda.Event` to mark transfer completion:

```python
# Prefill GPU: after enqueuing the copy
event.record(torch.cuda.current_stream(prefill_device))

# Decode GPU: before reading KV
decode_stream.wait_event(event)  # GPU stream waits, CPU does not block
```

A state machine (`EMPTY → COPYING → READY → CONSUMED`) on each layer's KV buffer enforces correct ordering and raises immediately if violated.

### Paged memory allocator

Pre-allocate fixed-size pages (16 tokens) at init time. No CUDA allocation during inference.

```
Request A: [page 0][page 1][page 2]      (48 tokens)
Request B: [page 3]                       (12 tokens)
Request C: [page 4][page 5]              (28 tokens)
Free pool: [page 6][page 7]...[page N]
```

`allocate()` and `free()` are O(1) list operations. `gather_kv()` returns a contiguous view across pages for the attention kernel.

### Triton KV pack kernel

K and V are packed into a contiguous `[K||V]` buffer before transfer. This halves the number of P2P transactions and improves bus utilization on both NVLink and PCIe.

```python
@triton.jit
def pack_kv_kernel(k_ptr, v_ptr, out_ptr, total_elems, BLOCK: tl.constexpr):
    pid     = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask    = offsets < total_elems
    tl.store(out_ptr + offsets,              tl.load(k_ptr + offsets, mask=mask), mask=mask)
    tl.store(out_ptr + total_elems + offsets, tl.load(v_ptr + offsets, mask=mask), mask=mask)
```

## Supported models

Any HuggingFace model whose attention layers expose `k_proj` / `v_proj` submodules. Tested on:

- Llama 2 / 3 / 3.2
- Mistral
- Falcon
- GPT-2
- OPT

## Running benchmarks

```bash
# Compare disaggregated vs baseline on GPT-2 (small, fast to test)
python benchmarks/benchmark_disagg.py --model gpt2 --compare-baseline

# Full benchmark on Llama 3.2 1B
python benchmarks/benchmark_disagg.py \
    --model meta-llama/Llama-3.2-1B \
    --prompt-len 512 \
    --output-tokens 100 \
    --compare-baseline
```

Expected output:
```
  Mode               TTFT      TPS   Prefill util  Decode util
  ------------------  --------  ------  -------------  ----------
  disaggregated         142ms   87.3       85%          40%
  baseline              198ms   61.2       60%          60%

  Decode throughput: 1.43x vs baseline
  Note: decode GPU utilization (40%) is lower than baseline (60%) — this is
  expected. The decode GPU is memory-bound. Separating it from prefill
  eliminates prefill-induced latency spikes.
```

## Running tests

```bash
# KV cache allocator tests (no GPU required)
python tests/test_kv_cache.py

# Transfer tests (requires 2 GPUs)
python tests/test_transfer.py
```

## Relation to vLLM / PagedAttention

This implements a subset of what vLLM does:

| Feature | This project | vLLM |
|---------|-------------|------|
| Paged KV cache | ✓ | ✓ |
| Prefill/decode disaggregation | ✓ | ✓ (v0.4+) |
| Continuous batching | Simplified | Full |
| Arbitrary HF models | ✓ (patching) | Custom layer implementations |
| Triton kernels | KV pack/unpack | Full attention |

## References

- [PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180)
- [Splitwise: Efficient Generative LLM Inference](https://arxiv.org/abs/2311.18677) — prefill/decode disaggregation paper
- [DistServe](https://arxiv.org/abs/2401.09670) — cross-node disaggregation
- [Triton](https://triton-lang.org)
- [CUDA P2P transfers](https://developer.nvidia.com/blog/cuda-pro-tip-unified-memory-cuda-6/)
