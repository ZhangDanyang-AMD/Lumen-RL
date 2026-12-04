"""CPU contracts for the opt-in production ATOM forward-metadata cache."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[3] / "lumenrl/engine/inference/atom_patch/alignment_main.py"


def _load_alignment():
    name = f"_alignment_forward_cache_test_{id(object())}"
    spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Tensor:
    def __init__(self, identity: int, shape: tuple[int, ...], *, dtype="int32"):
        self.shape = shape
        self.dtype = dtype
        self.device = types.SimpleNamespace(type="cuda", index=0)
        self._version = 0
        self._pointer = identity * 4096

    def stride(self):
        result = []
        stride = 1
        for size in reversed(self.shape):
            result.append(stride)
            stride *= size
        return tuple(reversed(result))

    def data_ptr(self):
        return self._pointer

    def __len__(self):
        return self.shape[0]


class _Query(_Tensor):
    def __init__(self):
        super().__init__(30, (2, 32, 128), dtype="bfloat16")
        self.ndim = 3


def _fixture(*, prefill=False):
    tensors = {
        "cu_seqlens_q": _Tensor(1, (3,)),
        "context_lens": _Tensor(2, (2,)),
        "slot_mapping": _Tensor(3, (2,)),
        "cu_seqlens_k": _Tensor(4, (3,)),
        "block_tables": _Tensor(5, (2, 32)),
        "seq_starts": None,
        "batch_id_per_k_token": None,
    }
    metadata = types.SimpleNamespace(
        **tensors, max_seqlen_q=1, total_kv=6, has_cached=True
    )
    context = types.SimpleNamespace(
        is_dummy_run=False,
        is_prefill=prefill,
        scheduled_bs=2,
        forward_mode=types.SimpleNamespace(use_cudagraph=False),
    )
    fwd_ctx = types.SimpleNamespace(
        context=context,
        attn_metadata=metadata,
        spec_decode_metadata=None,
        ubatch_slices=None,
    )
    rotary = types.SimpleNamespace(
        cos_cache=_Tensor(6, (4096,), dtype="bfloat16"),
        sin_cache=_Tensor(7, (4096,), dtype="bfloat16"),
    )
    impl = types.SimpleNamespace(
        _aligned_attention_max_len=8192,
        scale=128 ** -0.5,
        use_flash_layout=False,
        rotary_emb=rotary,
    )
    query = _Query()
    key_cache = types.SimpleNamespace(
        shape=(64, 8, 16, 16, 8), dtype="bfloat16", device=query.device
    )
    value_cache = types.SimpleNamespace(
        shape=(64, 8, 2, 128, 8), dtype="bfloat16", device=query.device
    )
    return impl, query, key_cache, value_cache, fwd_ctx, tensors


class ForwardMetadataCacheTests(unittest.TestCase):
    def setUp(self):
        self.alignment = _load_alignment()
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def _install_fake_validator(self):
        calls = []

        def validator(*args, **kwargs):
            result = object()
            position = kwargs.get("positions", args[5] if len(args) > 5 else None)
            calls.append((position, result))
            return result

        self.alignment._batch = validator
        return calls, validator

    def test_cache_is_default_off(self):
        calls, validator = self._install_fake_validator()
        self.alignment._install_forward_metadata_cache()
        self.assertIs(self.alignment._batch, validator)
        self.assertEqual(calls, [])

    def test_decode_writer_validation_is_reused_by_attention(self):
        os.environ["LUMENRL_ATOM_FORWARD_META_CACHE"] = "1"
        calls, _ = self._install_fake_validator()
        self.alignment._install_forward_metadata_cache()
        impl, q, key, value, ctx, _ = _fixture()
        positions = _Tensor(8, (2,))

        first = self.alignment._batch(impl, q, key, value, ctx, positions)
        second = self.alignment._batch(impl, q, key, value, ctx)
        third = self.alignment._batch(impl, q, key, value, ctx, positions)

        self.assertIs(first, second)
        self.assertIs(first, third)
        self.assertEqual(len(calls), 1)

    def test_each_new_positions_tensor_is_validated_before_reuse(self):
        os.environ["LUMENRL_ATOM_FORWARD_META_CACHE"] = "1"
        calls, _ = self._install_fake_validator()
        self.alignment._install_forward_metadata_cache()
        impl, q, key, value, ctx, _ = _fixture()
        first_positions = _Tensor(8, (2,))
        next_positions = _Tensor(9, (2,))

        first = self.alignment._batch(impl, q, key, value, ctx, first_positions)
        next_result = self.alignment._batch(impl, q, key, value, ctx, next_positions)

        self.assertIs(first, next_result)
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[1][0], next_positions)

    def test_metadata_version_change_invalidates_forward_entry(self):
        os.environ["LUMENRL_ATOM_FORWARD_META_CACHE"] = "1"
        calls, _ = self._install_fake_validator()
        self.alignment._install_forward_metadata_cache()
        impl, q, key, value, ctx, tensors = _fixture()
        self.alignment._batch(impl, q, key, value, ctx)
        tensors["context_lens"]._version += 1

        self.alignment._batch(impl, q, key, value, ctx)

        self.assertEqual(len(calls), 2)

    def test_new_forward_context_invalidates_cached_result(self):
        os.environ["LUMENRL_ATOM_FORWARD_META_CACHE"] = "1"
        calls, _ = self._install_fake_validator()
        self.alignment._install_forward_metadata_cache()
        impl, q, key, value, first_ctx, _ = _fixture()
        next_ctx = _fixture()[4]
        self.alignment._batch(impl, q, key, value, first_ctx)

        self.alignment._batch(impl, q, key, value, next_ctx)

        self.assertEqual(len(calls), 2)

    def test_in_place_positions_change_is_revalidated(self):
        os.environ["LUMENRL_ATOM_FORWARD_META_CACHE"] = "1"
        calls, _ = self._install_fake_validator()
        self.alignment._install_forward_metadata_cache()
        impl, q, key, value, ctx, _ = _fixture()
        positions = _Tensor(8, (2,))
        self.alignment._batch(impl, q, key, value, ctx, positions)
        positions._version += 1

        self.alignment._batch(impl, q, key, value, ctx, positions)

        self.assertEqual(len(calls), 2)

    def test_prefill_never_uses_cached_decode_entry(self):
        os.environ["LUMENRL_ATOM_FORWARD_META_CACHE"] = "1"
        calls, _ = self._install_fake_validator()
        self.alignment._install_forward_metadata_cache()
        impl, q, key, value, ctx, _ = _fixture(prefill=True)

        self.alignment._batch(impl, q, key, value, ctx)
        self.alignment._batch(impl, q, key, value, ctx)

        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
