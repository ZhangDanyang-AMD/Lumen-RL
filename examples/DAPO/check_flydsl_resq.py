"""Check both fused stages against decoded ResQ, using uniform packed W per expert."""

import aiter
import torch
from aiter.fused_moe import LUMENRL_DUAL_PLANE, fused_moe

from lumenrl.quantization.mxfp4_kernels import resq_quantize


def decode(x):
    p, s = resq_quantize(x)
    code = torch.stack((p & 15, p >> 4), -1).long()
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    q = (lut[code & 7] * (1 - 2 * (code >> 3))).flatten(1)
    q *= torch.exp2(s.float() - 127).repeat_interleave(32, dim=1)
    return q.chunk(2)


def weights(n, k):
    w = torch.full((128, n, k // 2), 0x22, dtype=torch.uint8, device="cuda").view(
        aiter.dtypes.fp4x2
    )
    w.is_shuffled = True
    s = torch.full((128 * n, k // 32), 120, dtype=torch.uint8, device="cuda").view(
        aiter.dtypes.fp8_e8m0
    )
    # Vary FC1 magnitude and FC2 sign by expert to catch slot/token mixups.
    if n == 1536:
        s.view(torch.uint8).view(128, -1)[1::2].fill_(119)
    else:
        w.view(torch.uint8)[::3].fill_(0xAA)
    return w, s


def check_packing():
    from lumenrl.quantization.flydsl_resq import pack

    # Randomize routing order, including padding slots inside the live tiles.
    for m in (1, 17, 128, 257):
        count = (8 * m + 31) // 32 * 32
        pos = torch.randperm(count, device="cuda", dtype=torch.int32)
        ids = (pos // 8) | ((pos % 8) << 24)
        valid = torch.tensor([count], dtype=torch.int32, device="cuda")
        for fc2 in (False, True):
            rows, k = (m * 8, 768) if fc2 else (m, 2048)
            x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")

            def planes(fuse, x=x, ids=ids, valid=valid, m=m, fc2=fc2, count=count):
                p, s = pack(x, ids, valid, m, fc2=fc2, fuse=fuse)
                p = p.view(torch.uint8).as_strided((2, p.numel()), (p.numel(), 1))
                s = s.view(torch.uint8).as_strided(
                    (2, count * s.shape[1]), (s.numel(), 1)
                )
                return p, s

            ref, fused = planes("none"), planes("both")
            assert all(torch.equal(a, b) for a, b in zip(ref, fused)), (m, fc2)
    print("RESQ_PACK_BITWISE_OK", flush=True)


def check_checkpoint(model):
    import json
    from pathlib import Path

    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight
    from safetensors import safe_open

    from lumenrl.quantization.mxfp4 import quantize

    root = Path(model)
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load(i, projection):
        name = f"model.layers.0.mlp.experts.{i}.{projection}_proj.weight"
        with safe_open(root / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    def prepare(projections):
        # Only the first 8 experts are routed. Keep the dispatch geometry E=128.
        w = torch.stack(
            [torch.cat([load(i, p) for p in projections]) for i in range(8)]
        ).cuda()
        e, n, k = w.shape
        p, s = quantize(w)
        code = torch.stack((p & 15, p >> 4), -1).long()
        lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=w.device)
        q = (lut[code & 7] * (1 - 2 * (code >> 3))).flatten(1)
        q *= torch.exp2(s.float() - 127).repeat_interleave(32, dim=1)
        p = p.view(e, n, k // 2).repeat(16, 1, 1).view(aiter.dtypes.fp4x2)
        s = s.repeat(16, 1).view(aiter.dtypes.fp8_e8m0)
        opts = {"is_guinterleave": False, "gate_up": len(projections) == 2}
        w = moe_shuffle_weight(p, experts_cnt=128, **opts)
        w.is_shuffled = True
        return w, moe_shuffle_scale(s, 128, **opts), q.view(e, n, k)

    w1, s1, ref1 = prepare(["gate", "up"])
    w2, s2, ref2 = prepare(["down"])
    x = torch.randn(19, 2048, device="cuda", dtype=torch.bfloat16)
    route, ids = torch.randn(19, 8, device="cuda").softmax(-1).sort(descending=True)
    y = fused_moe(
        x,
        w1,
        w2,
        route,
        ids.int(),
        quant_type=aiter.QuantType.per_1x32,
        quant_dtype_a=aiter.dtypes.fp4x2,
        w1_scale=s1,
        w2_scale=s2,
    )
    gate, up = (sum(decode(x)) @ ref1.transpose(1, 2)).chunk(2, -1)
    h = (torch.nn.functional.silu(gate) * up).bfloat16()
    down = sum(decode(h.flatten(0, 1))).view_as(h) @ ref2.transpose(1, 2)
    ref = (down.transpose(0, 1) * route.scatter(1, ids, route).unsqueeze(-1)).sum(1)
    err = (y.float() - ref).norm() / ref.norm()
    print("CHECKPOINT_RESQ_CHECK", err.item(), flush=True)
    assert err < 0.035


if __name__ == "__main__":
    import os

    assert LUMENRL_DUAL_PLANE
    torch.manual_seed(42)
    check_packing()
    torch.manual_seed(42)
    w1, s1 = weights(1536, 2048)
    w2, s2 = weights(2048, 768)
    bench = os.getenv("RESQ_BENCH") == "1"
    for m in (1, 17, 64, 128, 257, 1024, 2048) if bench else (1, 17, 128, 257, 1024):
        x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16)
        ids = torch.rand(m, 128, device="cuda").topk(8).indices.int()
        route = torch.randn(m, 8, device="cuda").softmax(-1)

        def run(x=x, route=route, ids=ids):
            return fused_moe(
                x,
                w1,
                w2,
                route,
                ids,
                quant_type=aiter.QuantType.per_1x32,
                quant_dtype_a=aiter.dtypes.fp4x2,
                w1_scale=s1,
                w2_scale=s2,
            )

        y = run()
        a, r = decode(x)
        z = (a + r).sum(1, keepdim=True) / 128 * (1 - 0.5 * (ids % 2))
        h = (
            (torch.nn.functional.silu(z) * z)
            .bfloat16()
            .reshape(-1, 1)
            .expand(-1, 768)
            .contiguous()
        )
        a2, r2 = decode(h)
        down = (a2 + r2).sum(1).view(m, 8) / 128
        ref = (route * down * torch.where(ids % 3 == 0, -1.0, 1.0)).sum(1, keepdim=True)
        err = (y.float() - ref).norm() / ref.expand_as(y).norm().clamp_min(1e-6)
        print("RESQ_CHECK", m, err.item(), flush=True)
        assert err < 0.035
        if bench:
            import statistics

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run()
            for _ in range(10):
                graph.replay()
            times = []
            for _ in range(7):
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for _ in range(50):
                    graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000 / 50)
            assert (captured.float() - ref).norm() / ref.expand_as(y).norm().clamp_min(
                1e-6
            ) < 0.035
            print("RESQ_US", m, round(statistics.median(times), 2), flush=True)
    if os.getenv("MODEL"):
        check_checkpoint(os.environ["MODEL"])
