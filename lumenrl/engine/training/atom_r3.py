"""Hard route replay for Qwen3 on Megatron builds without RouterReplay."""

from contextlib import contextmanager

import torch


class AtomReplay:
    def __init__(self, model):
        self.routers = [layer.mlp.router for layer in model.decoder.layers]
        self.indices = None
        self.measure = False
        self.stats = []
        for i, router in enumerate(self.routers):
            cfg = router.config
            if (
                router.topk != 8
                or cfg.num_moe_experts != 128
                or router.score_function != "softmax"
                or cfg.moe_router_pre_softmax
                or cfg.moe_router_group_topk
                or router.expert_bias is not None
                or cfg.moe_expert_capacity_factor is not None
                or cfg.moe_z_loss_coeff
                or cfg.moe_router_topk_scaling_factor not in (1, None)
                or router.is_aux_loss_enabled()
                or router.routing_type == "sinkhorn"
            ):
                raise ValueError(
                    "ATOM R3 needs Qwen3 top-8 post-selection softmax without aux losses"
                )
            router.routing = self._wrap(i, router.routing)

    def _wrap(self, layer, natural):
        def routing(logits):
            if self.indices is None:
                return natural(logits)
            ids = self.indices[layer]
            x = logits.reshape(-1, 128)
            if x.size(0) != ids.size(0):
                raise ValueError("R3 route length does not match hidden states")
            self.seen.add(layer)
            if self.measure:
                probs, assigned = natural(logits)
                overlap = assigned.gather(1, ids).sum(1)
                vals = torch.stack(
                    (
                        overlap / 8.0,
                        (overlap == 8).float(),
                        (x.argmax(1) == ids[:, 0]).float(),
                    ),
                    1,
                )
                self.stats.append((vals * self.valid[:, None]).sum(0))
                return probs, assigned
            # Only the discrete IDs are fixed. Propagate gradients through the
            # current actor's selected logits, exactly as post-topk Megatron does.
            scores = x.gather(1, ids).softmax(-1, dtype=torch.float32).to(x.dtype)
            return (
                torch.zeros_like(x).scatter(1, ids, scores),
                torch.zeros_like(x, dtype=torch.bool).scatter_(1, ids, True),
            )

        return routing

    def bind(self, layers, rows, device):
        ids = torch.stack(layers)
        if (
            ids.shape != (len(self.routers), ids.size(1), 8)
            or (ids.sort(-1).values.diff(dim=-1) == 0).any()
        ):
            raise ValueError("R3 expects eight distinct experts per layer and token")
        if self.measure:
            valid = torch.zeros(ids.size(1), dtype=torch.bool)
            off = 0
            for _, _, length in rows:
                valid[off : off + length - 1] = True
                off += length
            self.valid = valid.to(device)
        self.seen = set()
        self.indices = ids.to(device)

    def clear(self):
        self.indices = None
        self.seen = set()

    @contextmanager
    def use(self, layers, rows, device, *, persist_for_recompute: bool = False):
        self.bind(layers, rows, device)
        ok = False
        try:
            yield
            if len(self.seen) != len(self.routers):
                raise RuntimeError("Not all actor routers consumed their ATOM routes")
            ok = True
        finally:
            if not (ok and persist_for_recompute):
                self.clear()
