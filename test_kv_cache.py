"""
tests/test_kv_cache.py
======================
Unit tests for the KV cache paged memory allocator.

These tests run without CUDA — they use CPU tensors to verify the
page allocation, state machine, and gather logic.
"""
import sys
import math
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from disaggregate.kv_cache import (
    PagePool, RequestKVCache, TransferState, PAGE_SIZE
)


def make_pool(num_pages=16, num_layers=4, num_heads=4, head_dim=64,
              device="cpu", debug=False):
    return PagePool(
        num_pages=num_pages, num_layers=num_layers,
        num_heads=num_heads, head_dim=head_dim,
        device=torch.device(device), debug=debug,
    )


class TestPagePool(unittest.TestCase):

    def test_allocate_and_free(self):
        pool = make_pool(num_pages=8)
        self.assertEqual(pool.free_count, 8)
        idx = pool.allocate()
        self.assertEqual(pool.free_count, 7)
        pool.free(idx)
        self.assertEqual(pool.free_count, 8)

    def test_exhaustion_raises(self):
        pool = make_pool(num_pages=2)
        pool.allocate()
        pool.allocate()
        with self.assertRaises(RuntimeError) as ctx:
            pool.allocate()
        self.assertIn("exhausted", str(ctx.exception))

    def test_free_returns_correct_page(self):
        pool = make_pool(num_pages=4)
        idx0 = pool.allocate()
        idx1 = pool.allocate()
        pool.free(idx0)
        # After freeing idx0, next allocate should return it
        idx2 = pool.allocate()
        self.assertEqual(idx2, idx0)

    def test_debug_poison(self):
        pool = make_pool(num_pages=2, debug=True)
        idx = pool.allocate()
        page = pool.get(idx, 0)
        # After allocation in debug mode, buffer is NOT poisoned (only on free)
        pool.free(idx)
        page = pool.get(idx, 0)
        # After free in debug mode, buffer should be NaN
        self.assertTrue(torch.all(torch.isnan(page.k)))
        self.assertTrue(torch.all(torch.isnan(page.v)))

    def test_bytes_allocated(self):
        pool = make_pool(num_pages=10, num_layers=4, num_heads=4, head_dim=64)
        # 2 (K+V) × 10 pages × 4 layers × PAGE_SIZE × 4 heads × 64 dim × 2 bytes (fp16)
        expected = 2 * 10 * 4 * PAGE_SIZE * 4 * 64 * 2
        self.assertEqual(pool.bytes_allocated, expected)

    def test_page_marks_in_use(self):
        pool = make_pool(num_pages=4)
        idx = pool.allocate()
        for layer_idx in range(pool.num_layers):
            self.assertTrue(pool.get(idx, layer_idx).in_use)
        pool.free(idx)
        for layer_idx in range(pool.num_layers):
            self.assertFalse(pool.get(idx, layer_idx).in_use)


class TestRequestKVCache(unittest.TestCase):

    def setUp(self):
        self.pool = make_pool(num_pages=16, num_layers=4, num_heads=4, head_dim=64)

    def test_initial_state(self):
        cache = RequestKVCache("req1", self.pool)
        self.assertEqual(cache.position, 0)
        self.assertEqual(len(cache.page_table), 1)

    def test_write_and_gather_single_token(self):
        cache = RequestKVCache("req1", self.pool)
        k = torch.ones(1, 4, 64)
        v = torch.ones(1, 4, 64) * 2
        cache.mark_ready(0)
        cache.write_token(0, k, v)
        cache.advance_position()
        k_out, v_out = cache.gather_kv(0)
        self.assertEqual(k_out.shape, (1, 4, 64))
        self.assertTrue(torch.allclose(k_out, k.squeeze(0)))
        self.assertTrue(torch.allclose(v_out, v.squeeze(0)))

    def test_write_multiple_tokens_across_pages(self):
        cache = RequestKVCache("req1", self.pool)
        n_tokens = PAGE_SIZE + 5   # spans two pages
        for i in range(n_tokens):
            k = torch.full((1, 4, 64), float(i))
            v = torch.full((1, 4, 64), float(i) * 2)
            cache.mark_ready(0)
            cache.write_token(0, k, v)
            cache.advance_position()

        k_out, v_out = cache.gather_kv(0)
        self.assertEqual(k_out.shape[0], n_tokens)
        # Check values are correct
        for i in range(n_tokens):
            self.assertAlmostEqual(k_out[i, 0, 0].item(), float(i), places=4)

    def test_page_boundary_allocates_new_page(self):
        cache = RequestKVCache("req1", self.pool)
        self.assertEqual(len(cache.page_table), 1)
        # Fill exactly one page
        for i in range(PAGE_SIZE):
            cache.mark_ready(0)
            cache.write_token(0, torch.zeros(1, 4, 64), torch.zeros(1, 4, 64))
            cache.advance_position()
        # On the next token a new page should be allocated
        cache.mark_ready(0)
        cache.write_token(0, torch.ones(1, 4, 64), torch.ones(1, 4, 64))
        self.assertEqual(len(cache.page_table), 2)

    def test_gather_before_ready_raises(self):
        cache = RequestKVCache("req1", self.pool)
        # State is EMPTY — gather should raise
        with self.assertRaises(RuntimeError) as ctx:
            cache.gather_kv(0)
        self.assertIn("gather_kv", str(ctx.exception))

    def test_gather_while_copying_raises(self):
        cache = RequestKVCache("req1", self.pool)
        cache.mark_copying(0)
        with self.assertRaises(RuntimeError) as ctx:
            cache.gather_kv(0)
        self.assertIn("in flight", str(ctx.exception))

    def test_free_returns_all_pages(self):
        pool = make_pool(num_pages=16)
        cache = RequestKVCache("req1", pool)
        # Write enough tokens to use 3 pages
        for i in range(PAGE_SIZE * 2 + 3):
            cache.mark_ready(0)
            cache.write_token(0, torch.zeros(1, 4, 64), torch.zeros(1, 4, 64))
            cache.advance_position()

        pages_used = len(cache.page_table)
        before_free = pool.free_count
        cache.free()
        self.assertEqual(pool.free_count, before_free + pages_used)
        self.assertEqual(len(cache.page_table), 0)
        self.assertEqual(cache.position, 0)

    def test_transfer_state_machine(self):
        cache = RequestKVCache("req1", self.pool)
        self.assertEqual(cache._layer_state[0], TransferState.EMPTY)
        cache.mark_copying(0)
        self.assertEqual(cache._layer_state[0], TransferState.COPYING)
        cache.mark_ready(0)
        self.assertEqual(cache._layer_state[0], TransferState.READY)
        self.assertTrue(cache.is_ready(0))

    def test_multiple_layers_independent(self):
        cache = RequestKVCache("req1", self.pool)
        cache.mark_ready(0)
        cache.mark_copying(1)
        # Layer 0 is ready, layer 1 is still copying
        self.assertTrue(cache.is_ready(0))
        self.assertFalse(cache.is_ready(1))

    def test_repr(self):
        cache = RequestKVCache("test_req", self.pool)
        r = repr(cache)
        self.assertIn("test_req", r)


class TestPoolUnderConcurrentRequests(unittest.TestCase):
    """Simulate multiple concurrent requests competing for pages."""

    def test_multiple_requests_no_collision(self):
        pool = make_pool(num_pages=64, num_layers=2)
        caches = [RequestKVCache(f"req{i}", pool) for i in range(4)]

        # Write different values into each request's cache
        for i, cache in enumerate(caches):
            for tok in range(5):
                cache.mark_ready(0)
                cache.write_token(0,
                    torch.full((1, 4, 64), float(i * 100 + tok)),
                    torch.zeros(1, 4, 64))
                cache.advance_position()

        # Gather and verify each request has its own data
        for i, cache in enumerate(caches):
            k_out, _ = cache.gather_kv(0)
            for tok in range(5):
                self.assertAlmostEqual(k_out[tok, 0, 0].item(),
                                       float(i * 100 + tok), places=3)

        # Free all caches
        for cache in caches:
            cache.free()
        self.assertEqual(pool.free_count, 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
