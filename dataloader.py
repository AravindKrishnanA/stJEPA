"""sharded dataset over preprocessed parquet shards."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator, List

import numpy as np
import pandas as pd
import torch
import torch.utils.data


def _pad_tokens(gene_idx_list, expr_val_list, max_genes: int):
    n = len(gene_idx_list)
    gene_out = np.zeros((n, max_genes), dtype=np.int64)
    expr_out = np.zeros((n, max_genes), dtype=np.float32)
    mask_out = np.zeros((n, max_genes), dtype=bool)

    for i, (gi, ev) in enumerate(zip(gene_idx_list, expr_val_list)):
        gi = np.asarray(gi, dtype=np.int64)
        ev = np.asarray(ev, dtype=np.float32)
        k = min(len(gi), max_genes)
        gene_out[i, :k] = gi[:k]
        expr_out[i, :k] = ev[:k]
        mask_out[i, :k] = True

    return gene_out, expr_out, mask_out


def _spatial_patch(coords, center, radius, max_cells):
    dist = np.linalg.norm(coords - center, axis=1)
    idx = np.where(dist <= radius)[0]
    if len(idx) > max_cells:
        idx = np.random.choice(idx, max_cells, replace=False)
    return idx


def _to_tensors(df_section, idx, max_genes):
    rows = df_section.iloc[idx]
    gi, ev, km = _pad_tokens(
        rows["gene_indices"].tolist(), rows["expr_values"].tolist(), max_genes
    )
    coords = rows[["x_um", "y_um"]].values.astype(np.float32)
    return {
        "gene_indices": torch.from_numpy(gi),
        "expr_values":  torch.from_numpy(ev),
        "key_mask":     torch.from_numpy(km),
        "coords":       torch.from_numpy(coords),
    }


class ShardedSectionDataset(torch.utils.data.IterableDataset):
    def __init__(
        self,
        shard_dir:      str | Path,
        split:          str   = "train",
        ctx_radius:     float = 150.0,
        tgt_radius:     float = 150.0,
        max_genes:      int   = 512,
        min_cells:      int   = 16,
        max_cells:      int   = 256,
        shuffle_shards: bool  = True,
    ):
        self.shard_dir      = Path(shard_dir)
        self.split          = split
        self.ctx_radius     = ctx_radius
        self.tgt_radius     = tgt_radius
        self.max_genes      = max_genes
        self.min_cells      = min_cells
        self.max_cells      = max_cells
        self.shuffle_shards = shuffle_shards

        index_path = self.shard_dir / "shard_index.parquet"
        if index_path.exists():
            idx = pd.read_parquet(index_path)
            shard_nums = sorted(idx[idx["split_name"] == split]["shard_idx"].unique())
            self._shard_paths = [self.shard_dir / f"shard_{i:04d}.parquet" for i in shard_nums]
        else:
            self._shard_paths = sorted(self.shard_dir.glob("shard_*.parquet"))

        if not self._shard_paths:
            raise FileNotFoundError(
                f"no shards in {self.shard_dir} for split={split!r}; run preprocess.py first"
            )

    _cycle: int = 0

    def __iter__(self) -> Iterator[dict]:
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info else 0
        if worker_info is None:
            shard_subset = list(self._shard_paths)
        else:
            shard_subset = [
                p for i, p in enumerate(self._shard_paths)
                if i % worker_info.num_workers == worker_info.id
            ]

        self._cycle += 1
        cycle = self._cycle
        print(
            f"[dataloader worker={wid} cycle={cycle}] __iter__ split={self.split!r}"
            f"  shards={len(shard_subset)}",
            flush=True,
        )
        if self.shuffle_shards:
            random.shuffle(shard_subset)

        yielded = 0
        for shard_path in shard_subset:
            for sample in self._iter_shard(shard_path, cycle):
                if yielded == 0:
                    print(
                        f"[dataloader worker={wid} cycle={cycle}]"
                        f" first sample from {shard_path.name}",
                        flush=True,
                    )
                yielded += 1
                yield sample
        print(f"[dataloader worker={wid} cycle={cycle}] epoch done  total_yielded={yielded}", flush=True)

    def _iter_shard(self, shard_path: Path, cycle: int = 0) -> Iterator[dict]:
        print(f"[dataloader cycle={cycle}] reading {shard_path.name} ...", flush=True)
        try:
            df = pd.read_parquet(shard_path)
        except Exception as e:
            print(f"[dataloader cycle={cycle}] FAILED {shard_path.name}: {e}", flush=True)
            return
        print(f"[dataloader cycle={cycle}] loaded  {shard_path.name}  rows={len(df)}", flush=True)

        df = df[df["split_name"] == self.split]
        if df.empty:
            return

        section_uids = df["section_uid"].unique()
        if self.shuffle_shards:
            np.random.shuffle(section_uids)

        for uid in section_uids:
            sec = df[df["section_uid"] == uid].reset_index(drop=True)
            yield from self._make_samples(sec, uid)

    def _make_samples(self, sec: pd.DataFrame, uid: str) -> Iterator[dict]:
        if len(sec) < self.min_cells * 2:
            return

        coords = sec[["x_um", "y_um"]].values.astype(np.float32)
        n = len(coords)

        for _ in range(8):
            ctx_center = coords[np.random.randint(n)]
            tgt_center = coords[np.random.randint(n)]

            ctx_idx = _spatial_patch(coords, ctx_center, self.ctx_radius, self.max_cells)
            tgt_idx = _spatial_patch(coords, tgt_center, self.tgt_radius, self.max_cells)

            if len(ctx_idx) < self.min_cells or len(tgt_idx) < self.min_cells:
                continue

            yield {
                "context":     _to_tensors(sec, ctx_idx, self.max_genes),
                "target":      _to_tensors(sec, tgt_idx, self.max_genes),
                "section_uid": uid,
            }


def collate_fn(samples: List[dict]) -> dict:
    def _pad_cells(tensor_list, fill=0):
        max_n = max(t.shape[0] for t in tensor_list)
        padded = []
        for t in tensor_list:
            pad = max_n - t.shape[0]
            if pad > 0:
                pad_shape = (pad, *t.shape[1:])
                t = torch.cat([t, t.new_full(pad_shape, fill)], dim=0)
            padded.append(t)
        return torch.stack(padded, dim=0)

    def _collate_patch(key):
        padded_key_mask = _pad_cells([s[key]["key_mask"] for s in samples], fill=False)
        return {
            "gene_indices": _pad_cells([s[key]["gene_indices"] for s in samples], fill=0),
            "expr_values":  _pad_cells([s[key]["expr_values"]  for s in samples], fill=0.0),
            "key_mask":     padded_key_mask,
            "coords":       _pad_cells([s[key]["coords"]       for s in samples], fill=0.0),
            "cell_mask":    padded_key_mask.any(dim=-1),
        }

    return {
        "context":      _collate_patch("context"),
        "target":       _collate_patch("target"),
        "section_uids": [s["section_uid"] for s in samples],
    }
