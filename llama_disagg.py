"""
examples/llama_disagg.py
=========================
End-to-end example: run Llama 3.2 1B with prefill/decode disaggregation.

Prefill (compute-bound, long prompt) runs on GPU 0.
Decode (memory-bound, token by token) runs on GPU 1.
KV cache is transferred async via P2P with CUDA event synchronization.

Requirements
------------
  pip install transformers accelerate
  2x CUDA GPUs (any size — 1B model fits on 2x 8GB easily)

Usage
-----
  python examples/llama_disagg.py
  python examples/llama_disagg.py --model gpt2  # smaller model for testing
"""
import argparse
import sys
import time

import torch

sys.path.insert(0, __file__.replace("examples/llama_disagg.py", ""))
from disaggregate import disaggregate


def run(model_name: str, prompt: str, max_new_tokens: int = 100) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
    )

    # One line — patches all attention layers for disaggregation
    patcher = disaggregate(
        model,
        prefill_device=0,
        decode_device=1,
        max_seq_len=2048,
        debug=True,   # NaN poisoning enabled — catches sync bugs immediately
    )

    print(f"\nPrompt ({len(tokenizer.encode(prompt))} tokens):")
    print(f"  {prompt[:80]}...")

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]

    # ── Prefill ───────────────────────────────────────────────────────────────
    patcher.new_request("demo_request")

    t_prefill_start = time.perf_counter()
    with torch.no_grad():
        prefill_out = model(input_ids.to("cuda:0"), use_cache=True)
    t_first_token = time.perf_counter()

    ttft_ms = (t_first_token - t_prefill_start) * 1000
    print(f"\nTime to first token: {ttft_ms:.1f} ms")
    print(f"Prefill GPU (cuda:0): compute-bound, high utilization")

    # ── Decode loop ───────────────────────────────────────────────────────────
    print(f"\nDecoding on cuda:1 (memory-bound)...")
    generated_tokens = []
    next_token = torch.argmax(prefill_out.logits[:, -1, :], dim=-1).unsqueeze(0)

    t_decode_start = time.perf_counter()
    for i in range(max_new_tokens):
        with torch.no_grad():
            out = model(next_token.to("cuda:1"), use_cache=True)
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1).unsqueeze(0)
        generated_tokens.append(next_token.item())

        if (i + 1) % 20 == 0:
            tps = (i + 1) / (time.perf_counter() - t_decode_start)
            print(f"  {i+1}/{max_new_tokens} tokens  ({tps:.1f} tok/s)", end="\r")

    t_done = time.perf_counter()
    patcher.end_request()

    decode_tps = max_new_tokens / (t_done - t_decode_start)
    print(f"\n\nDecode throughput: {decode_tps:.1f} tokens/sec")
    print(f"Decode GPU (cuda:1): memory-bound, lower utilization (expected)")

    # ── Output ────────────────────────────────────────────────────────────────
    output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    print(f"\nGenerated text:")
    print(f"  {output_text[:200]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--prompt", default=(
        "The key insight behind prefill/decode disaggregation is that these two "
        "phases of LLM inference have fundamentally different compute characteristics. "
        "Prefill processes the entire input prompt in parallel and is compute-bound, "
        "while decode generates tokens sequentially and is memory-bound because "
    ))
    parser.add_argument("--max-new-tokens", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("No CUDA GPUs found.")
        raise SystemExit(1)
    if torch.cuda.device_count() < 2:
        print(f"Need 2 GPUs, found {torch.cuda.device_count()}.")
        raise SystemExit(1)

    run(args.model, args.prompt, args.max_new_tokens)
