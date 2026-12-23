"""Torchrun placement for replicated or partitioned vocabulary heads and whole-question DP."""
from dataclasses import dataclass, replace
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Placement:
    tp: int = 1
    dp: int = 1
    rank: int = 0
    mesh: object = None

    def __post_init__(self):
        if min(self.tp, self.dp) < 1 or not 0 <= self.rank < self.tp * self.dp:
            raise ValueError("invalid TP/DP placement")

    def setup(self, config, device):
        if self.tp * self.dp != int(os.getenv("WORLD_SIZE", "1")):
            raise ValueError("torchrun world size must equal TP times DP")
        if self.tp * self.dp == 1:
            return self, {}
        if device.type == "cuda":
            torch.cuda.set_device(device)
        if not dist.is_initialized():
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        from torch.distributed.device_mesh import init_device_mesh
        if self.tp > 1 and (device.type != "cuda" or any(n % self.tp for n in
                (config.num_attention_heads, config.num_key_value_heads, config.intermediate_size))):
            raise ValueError("TP needs CUDA and divisible query, KV and intermediate widths")
        mesh = init_device_mesh(device.type, (self.dp, self.tp), mesh_dim_names=("dp", "tp"))
        active = replace(self, mesh=mesh)
        if self.tp == 1:
            return active, {}
        return active, dict(device_mesh=mesh["tp"], tp_plan={
            f"model.{k}": v for k, v in config.base_model_tp_plan.items()
        })

    def validate(self, adapter):
        from flash_core_eval.results import _validate_vocab_ranges

        if self.tp == 1:
            if adapter.vocab_range is not None:
                raise ValueError("a sharded benchmark head requires TP")
            return None
        # The independent reference runs before FlashCoreEval prepares its own workload.
        peers = self.all_values((adapter.vocab_size, adapter.vocab_range))
        if len({(size, span is None) for size, span in peers}) != 1:
            raise ValueError("workers disagree on global vocabulary size or head placement")
        spans = [span for _, span in peers]
        for offset in range(0, len(spans), self.tp):
            _validate_vocab_ranges(spans[offset:offset + self.tp], adapter.vocab_size)
        validate_shards(adapter.model, self.tp, adapter.vocab_range)
        return self.mesh["tp"] if isinstance(self.mesh, Mapping) else self.mesh.get_group("tp")

    def partition_head(self, model):
        """Partition the benchmark-owned checkpoint once, before measurement."""
        head = model.lm_head
        vocab = model.config.vocab_size
        if not 1 < self.tp <= vocab or type(head) is not torch.nn.Linear or head.weight.size(0) < vocab:
            raise ValueError("vocabulary partitioning requires TP and a full linear checkpoint head")
        index = self.rank % self.tp
        start, stop = index * vocab // self.tp, (index + 1) * vocab // self.tp
        for name in ("weight", "bias"):
            value = getattr(head, name)
            if value is not None:
                setattr(head, name, torch.nn.Parameter(value.detach()[start:stop].clone(), requires_grad=False))
        head.out_features = stop - start
        return start, stop

    def barrier(self):
        if self.tp * self.dp > 1:
            dist.barrier()

    def replicas(self, value):
        """One copy of diagnostic evidence per DP replica, after TP agreement."""
        ranks = self.all_values(value)
        if any(v != ranks[i - i % self.tp] for i, v in enumerate(ranks)):
            raise ValueError("TP ranks disagree on geometry, execution or decisions")
        return tuple(ranks[::self.tp])

    def all_values(self, value):
        if self.tp * self.dp == 1:
            return [value]
        values = [None] * (self.tp * self.dp)
        dist.all_gather_object(values, value)
        return values

    @contextmanager
    def cache_directory(self, root):
        """Share one experiment cache across workers on a shared filesystem."""
        owner = TemporaryDirectory(dir=root) if self.rank == 0 else None
        try:
            path = self.all_values(owner.name if owner else None)[0]
            # Every host must see the owner directory before measured loading.
            if not all(self.all_values(Path(path).is_dir())):
                raise ValueError("benchmark cache requires a shared filesystem across hosts")
            yield path
        finally:
            self.barrier()
            if owner is not None:
                owner.cleanup()

    def maximum(self, value, device):
        if self.tp * self.dp == 1:
            return value
        scalar = torch.tensor(value, device=device, dtype=torch.float64)
        dist.all_reduce(scalar, op=dist.ReduceOp.MAX)
        return scalar.item()


def validate_shards(model, tp_size, vocab_range):
    cfg = model.config
    if any(n % tp_size for n in (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size)):
        raise ValueError("TP must divide the query heads, KV heads and MLP width")
    q_heads = cfg.num_attention_heads // tp_size
    kv_heads = cfg.num_key_value_heads // tp_size
    hidden, mlp, dim = cfg.hidden_size, cfg.intermediate_size // tp_size, cfg.head_dim
    expected = {"q_proj": (q_heads * dim, hidden), "k_proj": (kv_heads * dim, hidden),
                "v_proj": (kv_heads * dim, hidden), "o_proj": (hidden, q_heads * dim),
                "gate_proj": (mlp, hidden), "up_proj": (mlp, hidden), "down_proj": (hidden, mlp)}
    for layer in model.model.layers:
        for key, shape in expected.items():
            module = layer.self_attn if key in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
            if tuple(getattr(module, key).weight.shape) != shape:
                raise ValueError(f"{key} weight is not the expected local shard {shape}")
    start, stop = vocab_range or (0, cfg.vocab_size)
    rows, width = model.lm_head.weight.shape
    if not 0 <= start < stop <= cfg.vocab_size or rows < stop - start or width != hidden:
        raise ValueError("invalid local vocabulary head geometry")
    if any(p.device != model.lm_head.weight.device for p in model.parameters()):
        raise ValueError("model tensors must be local to this rank")
