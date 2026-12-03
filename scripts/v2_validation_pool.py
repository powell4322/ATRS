"""Materialize the frozen ML-1M teacher's eligible validation pools once per run."""

from pathlib import Path

import torch
from audit_v2_display import (
    DATA_SHA,
    TEACHER_SHA,
    FrozenPool,
    RankingOracle,
    SASRec,
    sha256,
)


def validation_pools(split, device):
    teacher = Path("runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt")
    if split.source_sha256 != DATA_SHA or sha256(teacher) != TEACHER_SHA:
        raise ValueError("mismatched ML-1M data or teacher weights")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    saved = torch.load(teacher, map_location="cpu", weights_only=True)
    model = SASRec(**saved["model_config"])
    model.load_state_dict(saved["model"])
    tap = FrozenPool()
    api = RankingOracle(model, editor=tap, cache=False, device=device, batch_size=64, exclude_history=True)
    rows = []
    users = sorted(split.users, key=lambda u: len(split.train[u]))
    for start in range(0, len(users), 64):
        batch = users[start : start + 64]
        api.predict_topk([split.train[u] for u in batch])
        if api.edit_fallbacks:
            raise ValueError("undersized validation pool")
        for u, (ctx, pool, scores) in zip(batch, tap.batch, strict=True):
            if len(set(pool)) != 200 or set(pool).intersection(split.train[u]):
                raise ValueError(f"invalid pool for {u}")
            rows.append((u, list(ctx), pool, scores))
    return rows
