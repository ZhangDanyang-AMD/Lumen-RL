"""Qwen3-30B-A3B-Base ATOM MATH-500 greedy comparison. Run one backend per process."""

import argparse
import json
import os
import re
import time
from pathlib import Path

PROMPT = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n{p}\n\n"
    'Remember to put your answer on its own line after "Answer:".'
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("bf16", "triton", "flydsl"))
    parser.add_argument("--model", default="/shm/models/Qwen3-30B-A3B-Base")
    parser.add_argument("--data", type=Path, default=Path("/shm/math500.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    assert len(rows) == 500
    params = {
        "model": args.model,
        "gpu_memory_utilization": 0.85,
        "enforce_eager": os.getenv("RESQ_GRAPH") != "1",
        "trust_remote_code": True,
        "tensor_parallel_size": 1,
        "max_num_batched_tokens": 32768,
        "max_num_seqs": 128,
        "max_model_len": 2304,
    }
    os.environ.pop("LUMENRL_ABL_NO_DENSE", None)
    os.environ.pop("LUMENRL_ROLLOUT_MXFP4", None)
    if args.backend != "bf16":
        os.environ["ATOM_USE_TRITON_MOE"] = str(int(args.backend == "triton"))
        os.environ["LUMENRL_ROLLOUT_MXFP4"] = json.dumps(
            {
                "rollout": True,
                "training": False,
                "resq": "act",
                "num_first_layers_in_bf16": 0,
                "num_last_layers_in_bf16": 4,
                "moe_experts": True,
            }
        )
        params.update(
            runner_qualname="lumenrl.engine.inference.mxfp4_model_runner.MXFP4ModelRunner",
            online_quant_config={
                "layer_quant_config": {"*mlp.experts": "mxfp4"},
                "exclude_layer": [
                    f"model.layers.{i}.mlp.experts" for i in range(44, 48)
                ],
            },
        )
    import aiter

    _ = aiter.QuantType
    from atom import SamplingParams
    from atom.rollout.async_engine import AsyncLLMEngine

    llm = AsyncLLMEngine(**params)
    prompts = [PROMPT.format(p=r["problem"]) for r in rows]
    sp = SamplingParams(max_tokens=1024, temperature=0.0, top_p=1.0, top_k=1)
    start = time.perf_counter()
    outputs = llm.generate(prompts, sp)
    seconds = time.perf_counter() - start
    assert len(outputs) == len(rows)
    results = [
        {
            "text": o["text"],
            "tokens": o["num_tokens_output"],
            "finish": o["finish_reason"],
            "answer": row["answer"],
        }
        for o, row in zip(outputs, rows)
    ]
    report = {
        "backend": args.backend,
        "eager": params["enforce_eager"],
        "pack": os.getenv("RESQ_FUSE", "none"),
        "seconds": seconds,
        "tok_s": sum(o["tokens"] for o in results) / seconds,
    }
    args.out.write_text(json.dumps({"report": report, "results": results}))
    from math_verify import parse, verify

    for item in results:
        lines = re.findall(r"(?i)Answer\s*:\s*([^\n]+)", item["text"][-400:])
        candidate = lines[-1].strip().rstrip(".").strip("$ ") if lines else ""
        item["correct"] = bool(
            candidate
            and verify(parse("$" + item["answer"] + "$"), parse("$" + candidate + "$"))
        )
    report["correct"] = sum(o["correct"] for o in results)
    print("MATH500", report, flush=True)
    args.out.write_text(json.dumps({"report": report, "results": results}))


if __name__ == "__main__":
    main()
