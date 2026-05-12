"""phase 9: preprocess trainable sections into parquet shards."""

import gc
import sys
import time
import traceback
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as ss

sys.path.insert(0, str(Path(__file__).parent))
from normalization_pipeline import normalize_to_lognorm, zscore_stats


OUT_DIR         = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")
SHARD_DIR       = OUT_DIR / "shards"
CELLS_PER_SHARD = 200_000
MIN_DETECTED    = 10
MAX_CELLS_SEC   = 30_000

PLATFORM_IDS = {p: i for i, p in enumerate(
    ["cellxgene_mixed", "cosmx_nanostring", "stereo_seq",
     "vizgen_merfish", "xenium_10x", "xenium_sodb"]
)}
ORGANISM_IDS = {o: i for i, o in enumerate(
    ["drosophila", "human", "mouse", "xenopus", "zebrafish"]
)}

SHARD_SCHEMA = pa.schema([
    pa.field("section_uid",    pa.string()),
    pa.field("cell_local_idx", pa.int32()),
    pa.field("x_um",           pa.float32()),
    pa.field("y_um",           pa.float32()),
    pa.field("gene_indices",   pa.list_(pa.int32())),
    pa.field("expr_values",    pa.list_(pa.float32())),
    pa.field("platform_id",    pa.int8()),
    pa.field("organism_id",    pa.int8()),
    pa.field("split_name",     pa.string()),
])


manifest   = pd.read_parquet(OUT_DIR / "corpus_manifest.parquet").set_index("filepath_rel")
splits_df  = pd.read_parquet(OUT_DIR / "splits.parquet")
norm_df    = pd.read_parquet(OUT_DIR / "normalization_states.parquet").set_index("filepath_rel")
sec_ids_df = pd.read_parquet(OUT_DIR / "section_ids.parquet").set_index("filepath_rel")
gene_map   = pd.read_parquet(OUT_DIR / "gene_index_map.parquet").set_index("filepath_rel")

print(f"total sections to process: {len(splits_df)}", flush=True)

SHARD_DIR.mkdir(exist_ok=True)

existing_shards = sorted(SHARD_DIR.glob("shard_*.parquet"))
processed_uids: set = set()
for sp in existing_shards:
    try:
        df_s = pq.read_table(sp, columns=["section_uid"]).to_pandas()
        processed_uids.update(df_s["section_uid"].unique())
    except Exception:
        pass

if processed_uids:
    print(f"resuming: {len(processed_uids)} sections in {len(existing_shards)} existing shards.",
          flush=True)


shard_idx = len(existing_shards)
shard_cell_count = 0
_writer = None
index_rows = []
error_log = []
total_cells = 0


def _open_shard():
    global _writer, shard_idx, shard_cell_count
    path = SHARD_DIR / f"shard_{shard_idx:04d}.parquet"
    _writer = pq.ParquetWriter(path, SHARD_SCHEMA, compression="zstd", compression_level=3)
    shard_cell_count = 0
    print(f"  -> opened shard_{shard_idx:04d}.parquet", flush=True)


def _close_shard():
    global _writer, shard_idx
    if _writer is not None:
        _writer.close()
        _writer = None
        print(f"  -> closed shard_{shard_idx:04d}.parquet ({shard_cell_count:,} cells)", flush=True)
        shard_idx += 1


def _write_section_batch(uid, cell_local_idxs, x_coords, y_coords,
                         gi_flat, ev_flat, offsets,
                         platform_id, organism_id, split_nm):
    global _writer, shard_cell_count, total_cells

    n = len(cell_local_idxs)
    if n == 0:
        return

    if _writer is None:
        _open_shard()

    offsets_buf = pa.array(offsets, type=pa.int32())
    gi_buf = pa.array(gi_flat, type=pa.int32())
    ev_buf = pa.array(ev_flat, type=pa.float32())

    gi_pa = pa.ListArray.from_buffers(
        pa.list_(pa.int32()), n,
        [None, offsets_buf.buffers()[1]],
        children=[gi_buf],
    )
    ev_pa = pa.ListArray.from_buffers(
        pa.list_(pa.float32()), n,
        [None, offsets_buf.buffers()[1]],
        children=[ev_buf],
    )

    batch = pa.record_batch(
        {
            "section_uid":    pa.array([uid] * n, type=pa.string()),
            "cell_local_idx": pa.array(cell_local_idxs, type=pa.int32()),
            "x_um":           pa.array(x_coords, type=pa.float32()),
            "y_um":           pa.array(y_coords, type=pa.float32()),
            "gene_indices":   gi_pa,
            "expr_values":    ev_pa,
            "platform_id":    pa.array([platform_id] * n, type=pa.int8()),
            "organism_id":    pa.array([organism_id] * n, type=pa.int8()),
            "split_name":     pa.array([split_nm] * n, type=pa.string()),
        },
        schema=SHARD_SCHEMA,
    )
    _writer.write_batch(batch)
    shard_cell_count += n
    total_cells += n

    if shard_cell_count >= CELLS_PER_SHARD:
        _close_shard()


def _tokenize_section(X, gene_indices_file, already_zscored):
    n_cells = X.shape[0]

    if not already_zscored:
        mean, std = zscore_stats(X)

    sparse_in = ss.issparse(X)
    if sparse_in:
        X_csr = X.tocsr()

    cell_mask = np.zeros(n_cells, dtype=bool)
    gi_parts = []
    ev_parts = []
    offsets = [np.int32(0)]
    running = np.int32(0)

    for ci in range(n_cells):
        if sparse_in:
            rs = X_csr.indptr[ci]
            re = X_csr.indptr[ci + 1]
            loc_pos = X_csr.indices[rs:re]
            vals = X_csr.data[rs:re].astype(np.float32)
        else:
            row_d = X[ci]
            loc_pos = np.where(row_d > 0)[0]
            vals = row_d[loc_pos].astype(np.float32)

        vocab_all = gene_indices_file[loc_pos]
        valid = vocab_all >= 0
        if valid.sum() < MIN_DETECTED:
            continue

        loc_pos = loc_pos[valid]
        vocab = vocab_all[valid].astype(np.int32)
        vals = vals[valid].copy()

        if not already_zscored:
            vals = (vals - mean[loc_pos]) / std[loc_pos]

        gi_parts.append(vocab)
        ev_parts.append(vals)
        running += np.int32(len(vocab))
        offsets.append(running)
        cell_mask[ci] = True

    if not gi_parts:
        return cell_mask, np.array([], np.int32), np.array([], np.float32), np.zeros(1, np.int32)

    gi_flat = np.concatenate(gi_parts).astype(np.int32)
    ev_flat = np.concatenate(ev_parts).astype(np.float32)
    offsets_arr = np.array(offsets, dtype=np.int32)

    return cell_mask, gi_flat, ev_flat, offsets_arr


files_in_splits = splits_df["filepath_rel"].unique()
t0 = time.time()

for file_i, frel in enumerate(files_in_splits):
    file_splits = splits_df[splits_df["filepath_rel"] == frel]

    uids_needed = {f"{frel}::{r.section_id}" for _, r in file_splits.iterrows()}
    if uids_needed.issubset(processed_uids):
        print(f"[{file_i+1}/{len(files_in_splits)}] skip {frel}", flush=True)
        continue

    print(f"[{file_i+1}/{len(files_in_splits)}] {frel}", flush=True)

    try:
        row_m       = manifest.loc[frel]
        norm_state  = norm_df.loc[frel, "norm_state"]
        spatial_key = row_m["spatial_key"]
        factor      = float(row_m["to_microns_factor"])
        platform_id = np.int8(PLATFORM_IDS.get(row_m["platform"], 0))
        organism_id = np.int8(ORGANISM_IDS.get(row_m["organism"], 0))
        gene_idx_f  = gene_map.loc[frel, "gene_indices"]
        sec_labels  = sec_ids_df.loc[frel, "section_ids"]

        ad = anndata.read_h5ad(row_m["filepath_abs"], backed="r")

        for _, split_row in file_splits.iterrows():
            sid = int(split_row["section_id"])
            uid = f"{frel}::{sid}"
            split_nm = split_row["split_name"]

            if uid in processed_uids:
                continue

            cell_idx = np.where(sec_labels == sid)[0]
            if len(cell_idx) == 0:
                error_log.append(f"EMPTY: {uid}")
                continue

            if len(cell_idx) > MAX_CELLS_SEC:
                rng = np.random.default_rng(seed=sid)
                cell_idx = rng.choice(cell_idx, MAX_CELLS_SEC, replace=False)
                cell_idx.sort()

            coords_all = np.array(ad.obsm[spatial_key], dtype=np.float32)[:, :2] * factor
            coords_sec = coords_all[cell_idx]
            del coords_all

            X_sec = ad.X[cell_idx, :]
            layers_sec = None
            if norm_state == "raw_in_layers" and "counts" in ad.layers:
                layers_sec = {"counts": ad.layers["counts"][cell_idx, :]}

            X_ln, already_zscored = normalize_to_lognorm(X_sec, norm_state, layers=layers_sec)
            del X_sec, layers_sec

            cell_mask, gi_flat, ev_flat, offsets = _tokenize_section(
                X_ln, gene_idx_f, already_zscored
            )
            del X_ln
            gc.collect()

            n_accepted = int(cell_mask.sum())
            if n_accepted == 0:
                error_log.append(f"NO_CELLS: {uid}")
                continue

            acc_idx = np.where(cell_mask)[0]
            local_idx = cell_idx[acc_idx].astype(np.int32)
            x_um = coords_sec[acc_idx, 0]
            y_um = coords_sec[acc_idx, 1]

            _write_section_batch(
                uid, local_idx, x_um, y_um, gi_flat, ev_flat, offsets,
                int(platform_id), int(organism_id), split_nm,
            )

            index_rows.append({
                "section_uid": uid,
                "shard_idx":   shard_idx - (0 if _writer is not None else 1),
                "n_cells":     n_accepted,
                "split_name":  split_nm,
                "platform_id": int(platform_id),
                "organism_id": int(organism_id),
            })
            processed_uids.add(uid)

            print(f"    section {sid:>3}: {n_accepted:>6,} cells "
                  f"({len(gi_flat):,} tokens)  split={split_nm}", flush=True)

        ad.file.close()
        gc.collect()

    except Exception as e:
        tb = traceback.format_exc()
        error_log.append(f"FILE_ERROR: {frel}\n{tb}")
        print(f"  error: {e}", flush=True)
        continue

    elapsed = time.time() - t0
    print(f"  [{file_i+1}/{len(files_in_splits)}] elapsed {elapsed/60:.1f} min "
          f"total_cells={total_cells:,}", flush=True)

_close_shard()

if index_rows:
    idx_df = pd.DataFrame(index_rows)
    idx_df.to_parquet(SHARD_DIR / "shard_index.parquet", index=False)
    print(f"\nsaved -> shards/shard_index.parquet  ({len(idx_df)} sections)", flush=True)

if error_log:
    err_path = SHARD_DIR / "preprocess_errors.txt"
    with open(err_path, "w") as f:
        f.write("\n".join(error_log) + "\n")
    print(f"errors -> {err_path}  ({len(error_log)} entries)", flush=True)

print(f"\ndone. {total_cells:,} cells written.", flush=True)
