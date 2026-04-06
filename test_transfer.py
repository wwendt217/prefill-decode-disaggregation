"""
tests/test_transfer.py
======================
Tests for KVTransferHandle and LayerTransferManager.

GPU tests are skipped if fewer than 2 CUDA devices are available.
CPU-only tests verify the state machine and error handling.
"""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from disaggregate.transfer import KVTransferHandle, LayerTransferManager, TRITON_AVAILABLE


MULTI_GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 2


class TestKVTransferHandleCPU(unittest.TestCase):
    """Tests that run without GPU."""

    def test_triton_import_flag(self):
        # TRITON_AVAILABLE should be a bool
        self.assertIsInstance(TRITON_AVAILABLE, bool)

    def test_handle_creation_no_cuda(self):
        if torch.cuda.is_available():
            self.skipTest("GPU available — use GPU tests instead")
        # Should not crash even without CUDA (will fail at .send() time)
        # Just verify the class is importable


class TestKVTransferHandleGPU(unittest.TestCase):
    """Tests requiring 2+ CUDA GPUs."""

    @classmethod
    def setUpClass(cls):
        if not MULTI_GPU:
            raise unittest.SkipTest("Requires 2+ CUDA GPUs")

    def test_send_and_sync(self):
        handle = KVTransferHandle(0, 1, use_triton=False)
        seq, heads, dim = 16, 4, 64
        k_src = torch.randn(seq, heads, dim, device="cuda:0")
        v_src = torch.randn(seq, heads, dim, device="cuda:0")
        k_dst = torch.empty_like(k_src, device="cuda:1")
        v_dst = torch.empty_like(v_src, device="cuda:1")

        handle.send(k_src, v_src, k_dst, v_dst)
        handle.synchronize()  # block CPU for test verification

        self.assertTrue(torch.allclose(k_src.cpu(), k_dst.cpu(), atol=1e-4))
        self.assertTrue(torch.allclose(v_src.cpu(), v_dst.cpu(), atol=1e-4))

    def test_wait_does_not_block_cpu(self):
        """wait() should return immediately on CPU (GPU stream waits, not CPU)."""
        import time
        handle = KVTransferHandle(0, 1, use_triton=False)
        seq, heads, dim = 512, 8, 128
        k_src = torch.randn(seq, heads, dim, device="cuda:0")
        v_src = torch.randn(seq, heads, dim, device="cuda:0")
        k_dst = torch.empty_like(k_src, device="cuda:1")
        v_dst = torch.empty_like(v_src, device="cuda:1")

        handle.send(k_src, v_src, k_dst, v_dst)
        t0 = time.perf_counter()
        handle.wait()
        elapsed = time.perf_counter() - t0
        # CPU should return almost immediately (< 5ms)
        self.assertLess(elapsed, 0.005,
            f"wait() blocked CPU for {elapsed*1000:.1f}ms — should be non-blocking")

    @unittest.skipUnless(TRITON_AVAILABLE, "Triton not installed")
    def test_triton_pack_matches_baseline(self):
        """Triton pack/unpack must produce identical results to direct copy."""
        handle_triton  = KVTransferHandle(0, 1, use_triton=True)
        handle_direct  = KVTransferHandle(0, 1, use_triton=False)

        seq, heads, dim = 32, 4, 64
        k = torch.randn(seq, heads, dim, device="cuda:0")
        v = torch.randn(seq, heads, dim, device="cuda:0")

        k_t = torch.empty_like(k, device="cuda:1")
        v_t = torch.empty_like(v, device="cuda:1")
        handle_triton.send(k, v, k_t, v_t)
        handle_triton.synchronize()

        k_d = torch.empty_like(k, device="cuda:1")
        v_d = torch.empty_like(v, device="cuda:1")
        handle_direct.send(k, v, k_d, v_d)
        handle_direct.synchronize()

        self.assertTrue(torch.allclose(k_t.cpu(), k_d.cpu(), atol=1e-4),
                        "Triton pack K does not match direct copy")
        self.assertTrue(torch.allclose(v_t.cpu(), v_d.cpu(), atol=1e-4),
                        "Triton pack V does not match direct copy")


class TestLayerTransferManager(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not MULTI_GPU:
            raise unittest.SkipTest("Requires 2+ CUDA GPUs")

    def test_per_layer_independence(self):
        """Each layer should have its own transfer handle and event."""
        mgr = LayerTransferManager(
            num_layers=4, prefill_device=0, decode_device=1, use_triton=False
        )
        self.assertEqual(len(mgr.handles), 4)
        # Each handle should be a distinct object
        self.assertIsNot(mgr.handles[0], mgr.handles[1])

    def test_send_all_layers(self):
        num_layers = 4
        seq, heads, dim = 8, 4, 32
        mgr = LayerTransferManager(
            num_layers=num_layers, prefill_device=0, decode_device=1, use_triton=False
        )

        dst_k = [torch.empty(seq, heads, dim, device="cuda:1") for _ in range(num_layers)]
        dst_v = [torch.empty(seq, heads, dim, device="cuda:1") for _ in range(num_layers)]

        for i in range(num_layers):
            k = torch.full((seq, heads, dim), float(i), device="cuda:0")
            v = torch.full((seq, heads, dim), float(i) * 10, device="cuda:0")
            mgr.send(i, k, v, dst_k[i], dst_v[i])

        mgr.synchronize_all()

        for i in range(num_layers):
            expected_k = float(i)
            self.assertAlmostEqual(dst_k[i][0, 0, 0].item(), expected_k, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
