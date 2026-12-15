"""torchrun EP8 comparison: same tokens, serial RL vs THD vs single-stream control.

No rollout or checkpoint writes. The single-stream control is a shape baseline,
not a pretraining throughput measurement. The update cases use LR=0 to retain
identical parameters while exercising the optimizer.
"""

import json
import os
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    from lumenrl.core.protocol import DataProto
    from lumenrl.engine.training.megatron_native_engine import MegatronNativeEngine

    rank = dist.get_rank()
    assert dist.get_world_size() == 8
    root = Path(os.environ.get("MODEL", "/shm/models/Qwen3-30B-A3B-Base"))
    config = json.loads((root / "config.json").read_text())
    layers = int(os.getenv("LAYERS", config["num_hidden_layers"]))
    tail = int(os.getenv("TAIL", "4"))
    assert 0 <= tail < layers <= config["num_hidden_layers"]
    config["num_hidden_layers"] = layers
    tmp = TemporaryDirectory()
    path = Path(tmp.name)
    (path / "config.json").write_text(json.dumps(config))
    for file in root.glob("*.safetensors"):
        (path / file.name).symlink_to(file.resolve())
    os.environ["LUMENRL_LOCAL_VARLEN"] = "1"
    ec = {
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1,
        "expert_model_parallel_size": 8,
        "expert_tensor_parallel_size": 1,
        "sequence_parallel": False,
        "moe_grouped_gemm": False,
        "moe_token_dispatcher_type": "alltoall",
        "moe_router_dtype": None,
        "moe_aux_loss_coeff": 0.0,
        "build_optimizer": True,
        "moe_enable_routing_replay": os.getenv("R3_CHECK") == "1",
        "atom_r3": os.getenv("R3_CHECK") == "1",
        "mxfp4_moe_expert_recipe": "a4w4",
        "mxfp4_attn_linear_recipe": "a4w4",
        "mxfp4_moe_resq": True,
        "mxfp4_num_last_layers_bf16": tail,
        "use_transformer_engine": False,
        "enable_dynamic_batch": True,
        "max_tokens_per_gpu": 8192,
        "log_probs_chunk_size": 1024,
        "grad_reduce_in_fp32": False,
        "seed": 42,
    }
    oc = {
        "lr": 1e-6,
        "weight_decay": 0.1,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "clip_grad": 1.0,
        "lr_warmup_steps": 0,
    }
    engine = MegatronNativeEngine({"local_path": str(path)}, ec, oc, str(path))
    engine.initialize()
    engine.lr_scheduler = None
    for group in engine.optimizer.param_groups:
        group["lr"] = 0.0
    if os.getenv("R3_CHECK") == "1":
        from check_r3_actor import check

        check(engine, rank)
        dist.destroy_process_group()
        return
    torch.manual_seed(42 + rank)
    length = int(os.getenv("LEN", "768"))
    tokens = torch.randint(100, 10000, (8, length))
    events = []
    samples = {}

    def mark(name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append((name, event))

    def wrap(obj, attr, label):
        orig = getattr(obj, attr)

        def call(*args, **kwargs):
            mark(label + "_start")
            value = orig(*args, **kwargs)
            mark(label + "_end")
            return value

        setattr(obj, attr, call)

    wrap(engine, "_pp_forward_model", "model")
    wrap(engine.optimizer, "step", "opt")

    def timed(label, fn):
        events.clear()
        torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter()
        mark("begin")
        output = fn()
        mark("end")
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        parts = {"wall": elapsed, "model": 0.0, "opt": 0.0}
        for i, (name, event) in enumerate(events):
            if name.endswith("_end"):
                parts[name[:-4]] += events[i - 1][1].elapsed_time(event)
        parts["rest"] = elapsed - parts["model"] - parts["opt"]
        values = torch.tensor(list(parts.values()), device="cuda")
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        if rank == 0:
            mode, iteration, phase = label.split("/")
            if int(iteration) > 0:
                samples.setdefault(mode + "/" + phase, []).append(values[0].item())
            print(
                "PROFILE",
                label,
                "mb",
                sum(k == "model_start" for k, _ in events),
                "max_rank_ms",
                dict(zip(parts, values.tolist())),
                flush=True,
            )
        return output

    def lm_step():
        # Same initialized model/optimizer/EP groups, but CE over one continuous
        # stream instead of RL loss over independent responses.
        from megatron.core.pipeline_parallel import get_forward_backward_func

        engine._pp_setup_config()
        engine.module.train()
        engine._ddp.zero_grad_buffer()
        engine.optimizer.zero_grad()
        flat = tokens.flatten().cuda()

        def forward_step(di, model, *args, **kwargs):
            x = next(di[0] if isinstance(di, list) else di)
            logits, _ = engine._pp_forward_model(
                model, {"rows": [(0, 0, x.numel())], "ids_list": [x]}
            )

            def loss_fn(out):
                loss = torch.nn.functional.cross_entropy(
                    out.reshape(-1, out.shape[-1])[:-1].float(), x[1:]
                )
                return loss, {"lm_loss": loss.detach()}

            return logits, loss_fn

        get_forward_backward_func()(
            forward_step_func=forward_step,
            data_iterator=[iter([flat])],
            model=[engine._ddp],
            num_microbatches=1,
            seq_length=flat.numel(),
            micro_batch_size=1,
            forward_only=False,
        )
        ok, norm, _ = engine.optimizer.step()
        if not ok or not torch.isfinite(torch.as_tensor(norm)):
            raise RuntimeError("LM reference optimizer step failed")

    ref = None
    for mode in os.getenv("MODES", "serial,separate_thd,packed,lm").split(","):
        if mode == "lm":
            engine._local_varlen = True
            for i in range(int(os.getenv("REPEATS", "3"))):
                timed(f"lm/{i}/update", lm_step)
            continue
        engine._local_varlen = mode in ("packed", "separate_thd")
        engine._dynamic_batch = mode == "packed"
        ids = tokens.reshape(1, -1) if mode == "stream" else tokens
        am = torch.ones_like(ids)
        data = DataProto(tensors={"input_ids": ids, "attention_mask": am}, meta={})
        for i in range(int(os.getenv("REPEATS", "3"))):
            old = timed(
                f"{mode}/{i}/old",
                lambda data=data: engine.engine_compute_log_probs(data),
            )["log_probs"]
            if i == 0 and mode in ("serial", "separate_thd"):
                ref = old.detach().clone()
            if i == 0 and mode == "packed" and ref is not None:
                diff = (ref.float() - old.float()).abs()
                print("PARITY", rank, diff.mean().item(), diff.max().item(), flush=True)
            batch = DataProto(
                tensors={
                    "input_ids": ids,
                    "attention_mask": am,
                    "old_log_probs": old,
                    "advantages": torch.ones(ids.size(0)),
                    "response_mask": am.clone(),
                },
                meta={
                    "algorithm": "dapo",
                    "temperature": 1.0,
                    "dp_size": 8,
                    "global_batch_size": ids.size(0) * 8,
                    "batch_num_tokens": am.numel() * 8,
                    "algo_config": {"dapo": {"loss_agg_mode": "token-mean"}},
                },
            )
            metrics = timed(
                f"{mode}/{i}/update",
                lambda batch=batch: engine.engine_update_policy(batch),
            )
            if metrics["lr"] != 0.0 or not torch.isfinite(
                torch.tensor(metrics["grad_norm"])
            ):
                raise RuntimeError(f"Invalid fixed-weight comparison {metrics}")
            if not rank:
                print("UPDATE", mode, metrics, flush=True)
    if not rank:
        medians = {key: statistics.median(times) for key, times in samples.items()}
        print("MEDIAN_MS", json.dumps(medians), flush=True)
        if "packed/update" in medians and "lm/update" in medians:
            print(
                "PACKED_OVER_LM",
                medians["packed/update"] / medians["lm/update"],
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
