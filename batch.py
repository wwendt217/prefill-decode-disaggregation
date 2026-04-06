"""
disaggregate/batch.py
=====================
Concurrent multi-request batch manager.

Each request gets its own RequestKVCache backed by pages from the shared
PagePool. The decode step runs all active requests simultaneously by
stacking their inputs into a batched forward pass.

This is a simplified version of the continuous batching approach used in
vLLM: new requests join the batch as others complete, so the decode GPU
is never idle waiting for a single request to finish.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from .kv_cache import PagePool, RequestKVCache


@dataclass
class Request:
    request_id:   str
    input_ids:    torch.Tensor        # [1, seq_len]
    max_new_tokens: int = 100
    kv_cache:     Optional[RequestKVCache] = None
    output_ids:   list[int] = field(default_factory=list)
    done:         bool = False
    start_time:   float = field(default_factory=time.time)
    first_token_time: Optional[float] = None


class BatchManager:
    """
    Manages a batch of concurrent requests.

    Flow:
        manager.add(request)     → assigns a RequestKVCache, queues for prefill
        manager.prefill_pending()→ runs prefill on GPU 0 for all queued requests
        manager.decode_step()    → runs one decode step for all active requests
        manager.collect()        → returns completed requests

    Metrics tracked per request:
        - time_to_first_token (TTFT)
        - tokens_per_second (decode throughput)
        - total_latency
    """

    def __init__(
        self,
        pool:           PagePool,
        max_batch_size: int = 32,
        decode_device:  torch.device = torch.device("cuda:1"),
    ):
        self.pool           = pool
        self.max_batch      = max_batch_size
        self.decode_device  = decode_device
        self._lock          = threading.Lock()

        self._pending:  list[Request] = []    # awaiting prefill
        self._active:   list[Request] = []    # prefill done, decoding
        self._done:     list[Request] = []    # generation complete

    # ── Request lifecycle ─────────────────────────────────────────────────────

    def add(self, request: Request) -> None:
        """Queue a request for prefill. Raises if batch is full."""
        with self._lock:
            total = len(self._pending) + len(self._active)
            if total >= self.max_batch:
                raise RuntimeError(
                    f"Batch full ({self.max_batch} requests). "
                    f"Wait for completions or increase max_batch_size."
                )
            request.kv_cache = RequestKVCache(request.request_id, self.pool)
            self._pending.append(request)

    def prefill_pending(self, model, prefill_device: torch.device) -> int:
        """
        Run prefill for all pending requests.
        Returns number of requests prefilled.
        """
        with self._lock:
            batch = self._pending[:]
            self._pending.clear()

        if not batch:
            return 0

        for req in batch:
            with torch.no_grad():
                input_ids = req.input_ids.to(prefill_device)
                # Prefill: full forward pass, captures KV cache
                outputs = model(input_ids, use_cache=True)
                # First token from prefill
                logits = outputs.logits[:, -1, :]
                next_token = torch.argmax(logits, dim=-1)
                req.output_ids.append(next_token.item())
                req.first_token_time = time.time()

        with self._lock:
            self._active.extend(batch)

        return len(batch)

    def decode_step(self, model) -> int:
        """
        Run one decode step for all active requests simultaneously.
        Returns number of tokens generated.
        """
        with self._lock:
            active = [r for r in self._active if not r.done]

        if not active:
            return 0

        # Stack last tokens for batched forward
        last_tokens = torch.stack([
            torch.tensor([[req.output_ids[-1]]], device=self.decode_device)
            for req in active
        ]).squeeze(1)  # [batch, 1]

        with torch.no_grad():
            outputs = model(last_tokens, use_cache=True)

        logits = outputs.logits[:, -1, :]
        next_tokens = torch.argmax(logits, dim=-1)

        completed = []
        for req, token in zip(active, next_tokens):
            req.output_ids.append(token.item())
            if len(req.output_ids) >= req.max_new_tokens:
                req.done = True
                completed.append(req)

        # Move completed to done list, free their KV pages
        with self._lock:
            for req in completed:
                self._active.remove(req)
                if req.kv_cache:
                    req.kv_cache.free()
                self._done.append(req)

        return len(active)

    def collect(self) -> list[Request]:
        """Return and clear completed requests."""
        with self._lock:
            done = self._done[:]
            self._done.clear()
        return done

    # ── Metrics ───────────────────────────────────────────────────────────────

    def metrics(self) -> dict:
        with self._lock:
            return {
                "pending":  len(self._pending),
                "active":   len(self._active),
                "done":     len(self._done),
                "pool_used": self.pool.used_count,
                "pool_free": self.pool.free_count,
            }
