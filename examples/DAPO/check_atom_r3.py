"""Capture real ATOM routes with ragged prompts, n=2, chunking and graph decode."""

import json
import os

import torch

from lumenrl.engine.inference import atom_routes


def main():
    directory = atom_routes.setup()
    os.environ["LUMENRL_ROLLOUT_MXFP4"] = json.dumps(
        {
            "rollout": True,
            "training": False,
            "resq": "act",
            "num_first_layers_in_bf16": 0,
            "num_last_layers_in_bf16": 4,
            "moe_experts": True,
            "fp4_only": True,
            "bf16_modules": json.loads(os.getenv("TEST_BF16_MODULES", "[]")),
        }
    )
    import aiter

    _ = aiter.QuantType
    from atom import SamplingParams
    from atom.rollout.async_engine import AsyncLLMEngine

    engine = AsyncLLMEngine(
        model="/shm/models/Qwen3-30B-A3B-Base",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.65,
        enforce_eager=False,
        compilation_config={
            "level": int(os.getenv("TEST_COMPILE_LEVEL", "3")),
            "cudagraph_capture_sizes": list(range(1, 9)),
        },
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        max_model_len=1536,
        enable_prefix_caching=False,
        trust_remote_code=True,
        runner_qualname="lumenrl.engine.inference.mxfp4_model_runner.MXFP4ModelRunner",
        online_quant_config={
            "layer_quant_config": {"*mlp.experts": "mxfp4"},
            "exclude_layer": [f"model.layers.{i}.mlp.experts" for i in range(44, 48)],
        },
    )
    atom_routes.bind_outputs(engine)
    with open("/shm/math500.jsonl") as source:
        rows = [json.loads(line) for line in source][:8]
    prompts = [
        engine.tokenizer.encode(
            "Solve step by step. " + r["problem"], add_special_tokens=False
        )
        for r in rows
    ]
    sp = SamplingParams(
        max_tokens=96, temperature=1.0, top_p=1.0, top_k=-1, n=2, logprobs=True
    )
    outs = engine.generate(prompts, sp)
    assert len(outs) == 16
    data = []
    for p, out in zip([p for p in prompts for _ in range(2)], outs, strict=True):
        routes = torch.from_numpy(atom_routes.consume(directory.name, out, p))
        assert (routes.sort(-1).values.diff(dim=-1) != 0).all()
        data.append((p, list(out["token_ids"]), list(out["logprobs"]), routes))
    torch.save(data, "/shm/atom_r3.pt")
    print("R3_CAPTURE_OK", sum(len(row[-1]) for row in data), flush=True)


if __name__ == "__main__":
    main()
