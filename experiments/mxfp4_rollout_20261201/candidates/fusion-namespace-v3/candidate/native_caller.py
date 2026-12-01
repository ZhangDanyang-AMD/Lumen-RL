"""Default-off native caller for the public gfx950 MXFP4 A4W4 ASM op.

This module owns only dispatch and derived layouts. Weight quantization,
model parameters, and the plain fallback remain owned by the host runtime.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator


ENABLE_ENV = "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM"
PAD_M = 32768
EXPECTED_KERNEL = "_ZN5aiter45f4gemm_bf16_per1x32Fp4_BpreShuffle_256x256_psE"
EXPECTED_WEIGHT_UPDATER_SHA256 = "b599eabcb1d21befec0b087dbc99cbced966b0d613da027757cb3322a019832c"
EXPECTED_REFIT_MAIN_SHA256 = "7885cb7cbb190b7078768b45e44a3cc3ebbe2a4f06597dbfd81474e580017422"
EXPECTED_QUANT_MAIN_SHA256 = "6eb969784d4c2afdffb0aa7e0e45b7a61e92378e659972552b584e7707beda81"
M_VALUES = (32723, 32728, 32735, 32746, 32764, 32768)
PROJECTIONS = {"qkv_proj": (6144, 4096), "o_proj": (4096, 4096)}
ADMITTED_SHAPES = frozenset(
    (projection, (m, n, k))
    for projection, (n, k) in PROJECTIONS.items()
    for m in M_VALUES
)


class CallerUnavailable(RuntimeError):
    """The optional ASM caller cannot safely serve the current request."""


def _signature(tensor: Any) -> tuple[Any, ...]:
    try:
        version = getattr(tensor, "_version", None)
        version = int(version) if version is not None else None
    except (RuntimeError, TypeError, ValueError):
        version = None
    return (
        id(tensor),
        int(tensor.data_ptr()),
        tuple(int(v) for v in tensor.shape),
        tuple(int(v) for v in tensor.stride()),
        str(tensor.dtype),
        str(tensor.device),
        version,
    )


def _storage_identity(tensor: Any) -> tuple[Any, ...]:
    signature = _signature(tensor)
    return signature[:6]


@dataclass
class _Binding:
    name: str
    projection: str
    weight: Any
    scale: Any
    kernel_name: str
    split_k: int
    source_signature: tuple[Any, ...]
    scale_signature: tuple[Any, ...]
    prepared_weight: Any
    prepared_scale: Any
    generation: int


class NativeMxfp4Caller:
    """Route exact QKV/O large-M calls to AITER ASM behind an explicit opt-in.

    `reader` covers both selected and fallback MXFP4 calls. The refit context
    closes that reader gate before parameter writes and reopens it only after
    stable source addresses and rebuilt derived layouts are verified.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        torch: Any = None,
        gemm_a4w4_asm: Callable[..., Any] | None = None,
        shuffle_weight: Callable[..., Any] | None = None,
        shuffle_scale_gemm: Callable[..., Any] | None = None,
        get_gemm_config: Callable[..., Any] | None = None,
        device_fence: Callable[[], None] | None = None,
        initial_generation: int = 0,
    ) -> None:
        self.enabled = bool(enabled)
        self.torch = torch
        self.gemm_a4w4_asm = gemm_a4w4_asm
        self.shuffle_weight = shuffle_weight
        self.shuffle_scale_gemm = shuffle_scale_gemm
        self.get_gemm_config = get_gemm_config
        self.device_fence = device_fence
        if initial_generation < 0:
            raise ValueError("initial refit generation must be non-negative")
        if self.enabled and any(
            value is None
            for value in (
                torch,
                gemm_a4w4_asm,
                shuffle_weight,
                shuffle_scale_gemm,
                get_gemm_config,
                device_fence,
            )
        ):
            raise ValueError("enabled ASM caller needs public AITER ops and a refit device fence")

        self._cv = threading.Condition(threading.RLock())
        self._bindings: dict[str, _Binding] = {}
        self._generation = initial_generation
        self._pending_generation: int | None = None
        self._readers = 0
        self._failed = False
        self._confirmed_generation: int | None = None
        self._prepare_calls = 0
        self._prepare_wall_us_total = 0.0
        self._last_dispatch: dict[str, dict[str, Any]] = {}
        self._counts = {"asm_hit": 0, "plain_capture": 0, "plain_shape": 0,
                        "plain_unregistered": 0, "plain_stale_binding": 0}

    @classmethod
    def from_environment(
        cls, *, torch: Any = None, initial_generation: int = 0
    ) -> "NativeMxfp4Caller":
        """Build a caller only when the dedicated opt-in is exactly `1`."""
        if os.environ.get(ENABLE_ENV, "0") != "1":
            return cls(enabled=False, initial_generation=initial_generation)
        if torch is None:
            import torch as torch_module

            torch = torch_module
        from aiter.ops.gemm_op_a4w4 import gemm_a4w4_asm, get_GEMM_config
        from aiter.ops.shuffle import shuffle_weight
        from aiter.ops.triton.utils.shuffle import shuffle_scale_gemm

        def fence() -> None:
            torch.cuda.synchronize()

        caller = cls(
            enabled=True,
            torch=torch,
            gemm_a4w4_asm=gemm_a4w4_asm,
            shuffle_weight=shuffle_weight,
            shuffle_scale_gemm=shuffle_scale_gemm,
            get_gemm_config=get_GEMM_config,
            device_fence=fence,
            initial_generation=initial_generation,
        )
        caller._check_runtime()
        return caller

    def _check_runtime(self) -> None:
        if not self.enabled:
            return
        props = self.torch.cuda.get_device_properties(self.torch.cuda.current_device())
        if not str(getattr(props, "gcnArchName", "")).startswith("gfx950"):
            raise CallerUnavailable("native A4W4 ASM candidate requires gfx950")

    def register_layer(self, name: str, projection: str, layer: Any) -> bool:
        """Prepare one selected layer after its canonical weights are loaded."""
        if not self.enabled:
            return False
        if projection not in PROJECTIONS or projection == "lm_head":
            return False
        if getattr(layer, "mxfp4_2d", False) is not True:
            return False
        if name in self._bindings:
            raise ValueError(f"duplicate registered MXFP4 layer: {name}")
        weight = getattr(layer, "weight", None)
        scale = getattr(layer, "weight_scale", None)
        if weight is None or scale is None:
            return False
        n, k = PROJECTIONS[projection]
        if tuple(int(v) for v in getattr(layer, "_mxfp4_2d_shape", ())) != (n, k):
            return False
        if tuple(int(v) for v in weight.shape) != (n, k // 2):
            return False
        scale_rows = self._expand_scale_rows(scale, rows=n, scale_cols=k // 32)
        if tuple(int(v) for v in scale_rows.shape) != (n, k // 32):
            return False
        if any(int(v) % 32 for v in (n, k)):
            return False

        config = self.get_gemm_config(PAD_M, n, k)
        if not isinstance(config, dict):
            return False
        kernel_name = str(config.get("kernelName", ""))
        split_k = int(config.get("splitK", 0) or 0)
        if kernel_name != EXPECTED_KERNEL or split_k != 0:
            return False

        self.device_fence()
        prepare_started = time.perf_counter_ns()
        prepared_weight = self.shuffle_weight(self._as_u8(weight), layout=(16, 16))
        prepared_scale = self._shuffle_scales(scale_rows)
        self.device_fence()
        self._prepare_calls += 1
        self._prepare_wall_us_total += (time.perf_counter_ns() - prepare_started) / 1000.0
        self._bindings[name] = _Binding(
            name=name,
            projection=projection,
            weight=weight,
            scale=scale,
            kernel_name=kernel_name,
            split_k=split_k,
            source_signature=_signature(weight),
            scale_signature=_signature(scale),
            prepared_weight=prepared_weight,
            prepared_scale=prepared_scale,
            generation=self._generation,
        )
        return True

    @contextlib.contextmanager
    def _reader(self, generation: int) -> Iterator[None]:
        with self._cv:
            while self._pending_generation is not None and not self._failed:
                self._cv.wait()
            if self._failed:
                raise CallerUnavailable("MXFP4 ASM caller is fenced after failed refit")
            if generation != self._generation:
                raise CallerUnavailable(
                    f"reader generation {generation} != committed {self._generation}"
                )
            self._readers += 1
        try:
            yield
        finally:
            with self._cv:
                self._readers -= 1
                if self._readers == 0:
                    self._cv.notify_all()

    @contextlib.contextmanager
    def refit_transaction(self, generation: int) -> Iterator[int]:
        """Fence readers for one existing all-target in-place refit operation.

        The caller wraps the ModelRunner worker's existing refit cycle. On
        normal return, all derived layouts are refreshed before commit.
        Any exception or address change leaves the gate permanently closed.
        """
        with self._cv:
            if self._failed or self._pending_generation is not None:
                raise CallerUnavailable("another or failed refit transaction is active")
            if generation != self._generation + 1:
                raise CallerUnavailable(
                    f"explicit refit generation {generation} != next generation {self._generation + 1}"
                )
            self._pending_generation = generation
            self._confirmed_generation = None
            while self._readers:
                self._cv.wait()
        try:
            self.device_fence()
            yield generation
            if self._confirmed_generation != generation:
                raise CallerUnavailable(
                    "worker did not confirm a complete native refit commit receipt"
                )
            self._refresh_bindings(generation)
        except BaseException:
            with self._cv:
                self._failed = True
                self._pending_generation = None
                self._confirmed_generation = None
                self._cv.notify_all()
            raise
        with self._cv:
            self._generation = generation
            self._pending_generation = None
            self._confirmed_generation = None
            self._cv.notify_all()

    def confirm_refit_commit(
        self, generation: int, receipt: dict[str, Any], expected_target_count: int
    ) -> None:
        """Accept the existing worker's complete native quant/refit receipt."""
        with self._cv:
            if generation != self._pending_generation:
                raise CallerUnavailable("native refit receipt has no matching pending generation")
            if expected_target_count <= 0:
                raise CallerUnavailable("native refit target count must be positive")
            if (
                receipt.get("refit_installed") is not True
                or receipt.get("refit_generation") != generation
                or receipt.get("mxfp4_2d_target_count") != expected_target_count
            ):
                raise CallerUnavailable(
                    "native refit receipt does not attest the complete expected target generation"
                )
            self._confirmed_generation = generation

    def dispatch(
        self,
        *,
        name: str,
        projection: str,
        activation_fp4: Any,
        activation_scale: Any,
        weight: Any,
        weight_scale: Any,
        generation: int,
        output_dtype: Any,
        plain_call: Callable[[], Any],
        graph_capturing: bool | None = None,
    ) -> Any:
        """Use ASM for a qualified eager shape, otherwise execute the plain path."""
        if not self.enabled:
            return plain_call()
        with self._reader(generation):
            if graph_capturing is None:
                graph_capturing = self._is_capturing()
            if graph_capturing:
                self._counts["plain_capture"] += 1
                self._record_dispatch(name, {"strategy": "plain", "reason": "graph_capture"})
                return plain_call()
            if output_dtype != getattr(self.torch, "bfloat16", None):
                self._counts["plain_shape"] += 1
                self._record_dispatch(name, {"strategy": "plain", "reason": "output_dtype"})
                return plain_call()
            m = int(activation_fp4.shape[0])
            n = int(weight.shape[0])
            k = int(weight.shape[1]) * 2
            if (projection, (m, n, k)) not in ADMITTED_SHAPES:
                self._counts["plain_shape"] += 1
                self._record_dispatch(name, {
                    "strategy": "plain", "reason": "shape", "shape": [m, n, k]
                })
                return plain_call()
            binding = self._bindings.get(name)
            if binding is None:
                self._counts["plain_unregistered"] += 1
                self._record_dispatch(name, {"strategy": "plain", "reason": "unregistered"})
                return plain_call()
            if not self._binding_is_current(binding, projection, weight, weight_scale, generation):
                self._counts["plain_stale_binding"] += 1
                self._record_dispatch(name, {
                    "strategy": "plain", "reason": "stale_binding", "generation": generation
                })
                return plain_call()

            activation = self._as_u8(activation_fp4)
            activation_scales = self._expand_scale_rows(
                activation_scale, rows=m, scale_cols=k // 32
            )
            if m != PAD_M:
                activation, activation_scales = self._pad_activation(
                    activation, activation_scales, m=m, k=k
                )
            asm_scales = self._shuffle_scales(activation_scales)
            out = self.torch.empty(
                (PAD_M, n), dtype=output_dtype, device=activation.device
            )
            self.gemm_a4w4_asm(
                activation,
                binding.prepared_weight,
                self._as_u8(asm_scales),
                binding.prepared_scale,
                out,
                kernelName=binding.kernel_name,
                bpreshuffle=True,
                log2_k_split=binding.split_k,
            )
            self._counts["asm_hit"] += 1
            self._record_dispatch(name, {
                "strategy": "asm",
                "wrapper": "aiter.ops.gemm_op_a4w4.gemm_a4w4_asm",
                "kernel_name": binding.kernel_name,
                "shape": [m, n, k],
                "generation": generation,
                "status": "wrapper_returned",
            })
            return out[:m]

    def snapshot(self) -> dict[str, Any]:
        """Return bounded aggregate state without retaining tensor payloads."""
        with self._cv:
            return {
                "schema": "native-mxfp4-caller-receipt-v1",
                "enabled": self.enabled,
                "generation": self._generation,
                "pending_generation": self._pending_generation,
                "failed_closed": self._failed,
                "registered_layers": len(self._bindings),
                "derived_layout_prepare_calls": self._prepare_calls,
                "derived_layout_prepare_wall_us_total": self._prepare_wall_us_total,
                "counters": dict(self._counts),
                "last_dispatch_by_registered_layer": dict(self._last_dispatch),
            }

    @property
    def generation(self) -> int:
        with self._cv:
            return self._generation

    def _record_dispatch(self, name: str, record: dict[str, Any]) -> None:
        if name in self._bindings:
            self._last_dispatch[name] = record

    def _refresh_bindings(self, generation: int) -> None:
        prepare_started = time.perf_counter_ns()
        for binding in self._bindings.values():
            if _storage_identity(binding.weight) != self._storage_identity_from_signature(
                binding.source_signature
            ):
                raise CallerUnavailable(f"{binding.name}: refit changed weight storage identity")
            if _storage_identity(binding.scale) != self._storage_identity_from_signature(
                binding.scale_signature
            ):
                raise CallerUnavailable(f"{binding.name}: refit changed scale storage identity")
            new_weight = self.shuffle_weight(self._as_u8(binding.weight), layout=(16, 16))
            new_scale = self._shuffle_scales(
                self._expand_scale_rows(
                    binding.scale,
                    rows=int(binding.weight.shape[0]),
                    scale_cols=int(binding.weight.shape[1]) * 2 // 32,
                )
            )
            self._copy_layout_in_place(binding.prepared_weight, new_weight, binding.name)
            self._copy_layout_in_place(binding.prepared_scale, new_scale, binding.name)
            binding.source_signature = _signature(binding.weight)
            binding.scale_signature = _signature(binding.scale)
            binding.generation = generation
        self.device_fence()
        self._prepare_calls += 1
        self._prepare_wall_us_total += (time.perf_counter_ns() - prepare_started) / 1000.0

    @staticmethod
    def _storage_identity_from_signature(signature: tuple[Any, ...]) -> tuple[Any, ...]:
        return signature[:6]

    @staticmethod
    def _copy_layout_in_place(target: Any, source: Any, name: str) -> None:
        if (
            tuple(target.shape) != tuple(source.shape)
            or tuple(target.stride()) != tuple(source.stride())
            or target.dtype != source.dtype
            or target.device != source.device
        ):
            raise CallerUnavailable(f"{name}: derived layout changed; preserving address is required")
        target.copy_(source)

    @staticmethod
    def _binding_is_current(
        binding: _Binding, projection: str, weight: Any, scale: Any, generation: int
    ) -> bool:
        return (
            binding.projection == projection
            and binding.generation == generation
            and binding.weight is weight
            and binding.scale is scale
            and binding.source_signature == _signature(weight)
            and binding.scale_signature == _signature(scale)
        )

    def _is_capturing(self) -> bool:
        try:
            return bool(self.torch.cuda.is_current_stream_capturing())
        except Exception:
            return True

    def _as_u8(self, tensor: Any) -> Any:
        uint8 = getattr(self.torch, "uint8", None)
        return tensor if uint8 is None or tensor.dtype == uint8 else tensor.view(uint8)

    def _shuffle_scales(self, rows: Any) -> Any:
        n, cols = (int(v) for v in rows.shape)
        rows_padded = -(-n // 256) * 256
        cols_padded = -(-cols // 8) * 8
        if (n, cols) == (rows_padded, cols_padded) and rows.is_contiguous():
            padded = rows
        else:
            padded = self.torch.zeros(
                (rows_padded, cols_padded), dtype=rows.dtype, device=rows.device
            )
            padded[:n, :cols].copy_(rows)
        shuffled = self.shuffle_scale_gemm(
            padded, arch="gfx950", preshuffle_factor=32, scale_kwidth=8
        )
        return shuffled.reshape(rows_padded, cols_padded).contiguous()

    def _pad_activation(self, activation: Any, scales: Any, *, m: int, k: int):
        rows = self.torch.zeros(
            (PAD_M, k // 2), dtype=activation.dtype, device=activation.device
        )
        rows[:m].copy_(activation)
        scale_rows = self.torch.zeros(
            (PAD_M, k // 32), dtype=scales.dtype, device=scales.device
        )
        scale_rows[:m].copy_(scales)
        return rows, scale_rows

    @staticmethod
    def _expand_scale_rows(scale: Any, *, rows: int, scale_cols: int) -> Any:
        shape = tuple(int(v) for v in scale.shape)
        if shape == (rows, scale_cols):
            return scale
        if rows % 32 == 0 and shape == (rows // 32, scale_cols):
            return scale.unsqueeze(1).expand(rows // 32, 32, scale_cols).reshape(
                rows, scale_cols
            )
        raise ValueError(
            f"expected scale rows {(rows, scale_cols)} or "
            f"({rows // 32}, {scale_cols}), got {shape}"
        )


def install_worker_refit_hooks(
    updater_class: type,
    caller_getter: Callable[[Any], NativeMxfp4Caller],
    generation_getter: Callable[[Any], int],
    receipt_getter: Callable[[Any], dict[str, Any]],
    expected_target_count_getter: Callable[[Any], int],
    weight_quantizer: Callable[..., Any],
    *,
    enabled: bool = False,
    expected_worker_source_sha256: str = EXPECTED_WEIGHT_UPDATER_SHA256,
    expected_refit_source_sha256: str = EXPECTED_REFIT_MAIN_SHA256,
    expected_quant_main_sha256: str = EXPECTED_QUANT_MAIN_SHA256,
) -> bool:
    """Fence the actual ModelRunner worker's complete refit cycle.

    The named updater methods retain the host implementation. IPC and SHM
    `is_last` flags are the cycle boundary; the complete native MXFP4 receipt
    confirms paired quantized weight/scale writes. No parameter-write method
    is replaced. Worker, refit, and quantizer source hashes are checked.
    """
    if not enabled:
        return False
    if not all(callable(value) for value in (
        caller_getter, generation_getter, receipt_getter,
        expected_target_count_getter, weight_quantizer,
    )):
        raise CallerUnavailable("worker lifecycle getters and weight quantizer must be callable")
    worker_source = inspect.getsourcefile(updater_class)
    if worker_source is None:
        raise CallerUnavailable("cannot locate worker WeightUpdaterMixin source")
    with open(worker_source, "rb") as source_file:
        actual_source_sha256 = hashlib.sha256(source_file.read()).hexdigest()
    if actual_source_sha256 != expected_worker_source_sha256:
        raise CallerUnavailable(
            f"worker source drift: {actual_source_sha256} != {expected_worker_source_sha256}"
        )
    if not callable(getattr(updater_class, "_copy_into_param", None)):
        raise CallerUnavailable("worker WeightUpdaterMixin lacks _copy_into_param")
    native_receipt_method = getattr(updater_class, "get_lumen_refit_receipt", None)
    if not callable(native_receipt_method):
        raise CallerUnavailable("worker's native MXFP4 refit receipt is missing")
    receipt_source = inspect.getsourcefile(native_receipt_method)
    if receipt_source is None:
        raise CallerUnavailable("cannot locate native MXFP4 refit receipt source")
    with open(receipt_source, "rb") as source_file:
        actual_refit_sha256 = hashlib.sha256(source_file.read()).hexdigest()
    if actual_refit_sha256 != expected_refit_source_sha256:
        raise CallerUnavailable(
            f"native refit source drift: {actual_refit_sha256} != {expected_refit_source_sha256}"
        )
    quantizer_source = inspect.getsourcefile(weight_quantizer)
    if quantizer_source is None:
        raise CallerUnavailable("cannot locate native MXFP4 weight quantizer source")
    with open(quantizer_source, "rb") as source_file:
        actual_quant_main_sha256 = hashlib.sha256(source_file.read()).hexdigest()
    if actual_quant_main_sha256 != expected_quant_main_sha256:
        raise CallerUnavailable(
            f"native weight quantizer source drift: "
            f"{actual_quant_main_sha256} != {expected_quant_main_sha256}"
        )
    method_names = ("update_weights_from_ipc", "update_weights_from_shm")
    originals = {name: getattr(updater_class, name, None) for name in method_names}
    if any(not callable(method) for method in originals.values()):
        raise CallerUnavailable("worker updater lacks an IPC or SHM bucket method")
    for name, method in originals.items():
        parameters = inspect.signature(method).parameters
        if "bucket_meta" not in parameters or "is_last" not in parameters:
            raise CallerUnavailable(f"worker {name} ABI lacks bucket_meta/is_last")
    direct = getattr(updater_class, "update_weights", None)
    if not callable(direct):
        raise CallerUnavailable("worker updater lacks direct update_weights method")
    if getattr(updater_class, "_native_mxfp4_refit_hooks_v1", False):
        return True
    state_key = "_native_mxfp4_refit_cycle_v1"

    def _bucket_wrapper(name: str, original: Callable[..., Any]):
        signature = inspect.signature(original)

        @functools.wraps(original)
        def wrapped(self, *args, **kwargs):
            caller = caller_getter(self)
            if not caller.enabled:
                return original(self, *args, **kwargs)
            bound = signature.bind_partial(self, *args, **kwargs)
            is_last = bool(bound.arguments.get("is_last", True))
            state = self.__dict__.get(state_key)
            if state is None:
                generation = int(generation_getter(self))
                transaction = caller.refit_transaction(generation)
                transaction.__enter__()
                state = {"transaction": transaction, "method": name,
                         "generation": generation}
                self.__dict__[state_key] = state
            elif state["method"] != name:
                error = CallerUnavailable("IPC/SHM transport changed mid-refit cycle")
                self.__dict__.pop(state_key, None)
                state["transaction"].__exit__(type(error), error, error.__traceback__)
                raise error
            try:
                result = original(self, *args, **kwargs)
                if is_last:
                    receipt = receipt_getter(self)
                    expected_count = int(expected_target_count_getter(self))
                    caller.confirm_refit_commit(
                        state["generation"], receipt, expected_count
                    )
            except BaseException:
                self.__dict__.pop(state_key, None)
                import sys

                state["transaction"].__exit__(*sys.exc_info())
                raise
            if is_last:
                self.__dict__.pop(state_key, None)
                state["transaction"].__exit__(None, None, None)
            return result

        return wrapped

    for name, original in originals.items():
        setattr(updater_class, name, _bucket_wrapper(name, original))

    original_direct = direct

    @functools.wraps(original_direct)
    def fenced_direct(self, *args, **kwargs):
        caller = caller_getter(self)
        if not caller.enabled:
            return original_direct(self, *args, **kwargs)
        if self.__dict__.get(state_key) is not None:
            raise CallerUnavailable("direct refit cannot overlap a bucketed update")
        generation = int(generation_getter(self))
        with caller.refit_transaction(generation):
            result = original_direct(self, *args, **kwargs)
            receipt = receipt_getter(self)
            caller.confirm_refit_commit(
                generation, receipt, int(expected_target_count_getter(self))
            )
            return result

    setattr(updater_class, "update_weights", fenced_direct)
    setattr(updater_class, "_native_mxfp4_refit_hooks_v1", True)
    return True


def native_next_refit_generation(worker: Any) -> int:
    """Read the existing worker refit's explicit next generation token."""
    receipt = worker.get_lumen_refit_receipt(expect_committed=False)
    state = worker.__dict__.get("_lumen_mxfp4_refit_state")
    if not isinstance(state, dict) or state.get("expected") is not None:
        raise CallerUnavailable("native refit already has an open partial transaction")
    return int(state["generation"]) + 1


def native_complete_refit_receipt(worker: Any) -> dict[str, Any]:
    """Read the native receipt only after its complete all-target commit."""
    return worker.get_lumen_refit_receipt(expect_committed=True)


def native_expected_refit_target_count(
    worker: Any, *, expected_count: int = 144
) -> int:
    """Verify the receipt against an independently pinned model inventory."""
    if expected_count <= 0:
        raise CallerUnavailable("trusted MXFP4 refit target count must be positive")
    receipt = worker.get_lumen_refit_receipt(expect_committed=False)
    actual_count = int(receipt["mxfp4_2d_target_count"])
    if actual_count != expected_count:
        raise CallerUnavailable(
            f"native refit receipt target count {actual_count} != expected {expected_count}"
        )
    return expected_count
