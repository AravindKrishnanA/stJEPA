"""smoke test for the phase 9 pipeline: one section per norm state, in-memory only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import anndata
import scipy.sparse as ss

sys.path.insert(0, ".")
from normalization_pipeline import normalize_to_lognorm, zscore_stats


OUT_DIR = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")

manifest   = pd.read_parquet(OUT_DIR / "corpus_manifest.parquet").set_index("filepath_rel")
splits_df  = pd.read_parquet(OUT_DIR / "splits.parquet")
norm_df    = pd.read_parquet(OUT_DIR / "normalization_states.parquet").set_index("filepath_rel")
sec_ids_df = pd.read_parquet(OUT_DIR / "section_ids.parquet").set_index("filepath_rel")
gene_map   = pd.read_parquet(OUT_DIR / "gene_index_map.parquet").set_index("filepath_rel")

MIN_DETECTED = 10

test_states = {}
for ns in ("raw", "raw_in_layers", "lognormed", "lognormed_zscored"):
    subset = splits_df[
        splits_df["filepath_rel"].isin(norm_df[norm_df["norm_state"] == ns].index)
    ]
    if not subset.empty:
        test_states[ns] = subset.iloc[0]

print(f"testing {len(test_states)} norm states: {list(test_states.keys())}\n")

for ns, row in test_states.items():
    frel = row["filepath_rel"]
    sid = int(row["section_id"])
    print(f"-- {ns:25s}  {frel}  section {sid}")

    row_m = manifest.loc[frel]
    sec_labels = sec_ids_df.loc[frel, "section_ids"]
    gene_idxs = gene_map.loc[frel, "gene_indices"]
    spatial_key = row_m["spatial_key"]
    factor = float(row_m["to_microns_factor"])

    cell_idx = np.where(sec_labels == sid)[0]
    if len(cell_idx) > 500:
        cell_idx = cell_idx[:500]

    ad = anndata.read_h5ad(row_m["filepath_abs"], backed="r")
    coords = np.array(ad.obsm[spatial_key])[cell_idx, :2] * factor

    X_sec = ad.X[cell_idx, :]
    layers_sec = None
    if ns == "raw_in_layers" and "counts" in ad.layers:
        layers_sec = {"counts": ad.layers["counts"][cell_idx, :]}
    ad.file.close()

    X_ln, already_zscored = normalize_to_lognorm(X_sec, ns, layers=layers_sec)
    if not already_zscored:
        mean, std = zscore_stats(X_ln)

    n_accepted = 0
    tokens_per_cell = []
    X_csr = X_ln.tocsr() if ss.issparse(X_ln) else None
    for ci in range(len(cell_idx)):
        if X_csr is not None:
            rs, re = X_csr.indptr[ci], X_csr.indptr[ci + 1]
            local_pos = X_csr.indices[rs:re]
            vals = X_csr.data[rs:re].astype(float)
        else:
            local_pos = np.where(X_ln[ci] > 0)[0]
            vals = X_ln[ci, local_pos].astype(float)
        vocab_idx_all = gene_idxs[local_pos]
        valid = vocab_idx_all >= 0
        local_pos_v = local_pos[valid]
        vocab_idx = vocab_idx_all[valid]
        if len(vocab_idx) < MIN_DETECTED:
            continue
        if not already_zscored:
            vals = (vals[valid] - mean[local_pos_v]) / std[local_pos_v]
        tokens_per_cell.append(len(vocab_idx))
        n_accepted += 1

    print(f"   cells: {n_accepted}/{len(cell_idx)}"
          f"  avg_detected: {np.mean(tokens_per_cell):.0f}"
          f"  coords range: x=[{coords[:,0].min():.0f},{coords[:,0].max():.0f}]"
          f"  already_zscored={already_zscored}")
    print()


SHARD_DIR = OUT_DIR / "shards"
if SHARD_DIR.exists() and any(SHARD_DIR.glob("shard_*.parquet")):
    print("-- dataloader smoke test")
    from dataloader import ShardedSectionDataset, collate_fn
    import torch

    ds = ShardedSectionDataset(
        shard_dir=SHARD_DIR, split="train",
        ctx_radius=150.0, tgt_radius=150.0,
        max_genes=512, min_cells=16, max_cells=256,
        shuffle_shards=False,
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=4, num_workers=0, collate_fn=collate_fn
    )
    batch = next(iter(loader))
    ctx = batch["context"]
    tgt = batch["target"]
    print(f"  context gene_indices: {ctx['gene_indices'].shape}")
    print(f"  context coords:       {ctx['coords'].shape}")
    print(f"  target  gene_indices: {tgt['gene_indices'].shape}")
    print(f"  section_uids:         {batch['section_uids']}")
    print()
    print("dataloader ok.")
else:
    print("no shards found yet -- run preprocess.py first to test the dataloader.")

print("\nsmoke test done.")
