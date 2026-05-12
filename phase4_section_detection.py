"""phase 4: section structure detection via DBSCAN over spatial coordinates."""

import gc
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm


OUT_DIR       = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")
FIG_DIR       = OUT_DIR / "figures" / "phase_4"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = OUT_DIR / "corpus_manifest.parquet"

EPS_NN_K          = 5
EPS_MULTIPLIER    = 5.0
EPS_MAX_UM        = 500.0
MIN_SAMPLES       = 50
MIN_SECTION_CELLS = 500
EPS_SUBSAMPLE     = 10_000
DONOR_COLS        = ["donor_id", "sample_id", "sample"]

print("loading manifest ...")
manifest = pd.read_parquet(MANIFEST_PATH)
print(f"  {len(manifest)} files\n")


def get_spatial_coords(ad: anndata.AnnData) -> np.ndarray:
    for key in ("spatial", "X_spatial_coords", "spatial_coords"):
        if key in ad.obsm:
            return np.array(ad.obsm[key])[:, :2]
    if "center_x" in ad.obs.columns and "center_y" in ad.obs.columns:
        return np.column_stack([ad.obs["center_x"].values, ad.obs["center_y"].values])
    raise KeyError(f"no spatial coords. obsm keys: {list(ad.obsm.keys())}")


def estimate_eps(coords: np.ndarray) -> float:
    if len(coords) > EPS_SUBSAMPLE:
        idx = np.random.choice(len(coords), EPS_SUBSAMPLE, replace=False)
        sub = coords[idx]
    else:
        sub = coords
    k = min(EPS_NN_K + 1, len(sub))
    nn = NearestNeighbors(n_neighbors=k, algorithm="kd_tree").fit(sub)
    d, _ = nn.kneighbors(sub)
    return min(max(float(np.median(d[:, -1])) * EPS_MULTIPLIER, 1.0), EPS_MAX_UM)


secid_path = OUT_DIR / "section_ids.parquet"
secid_schema = pa.schema([
    ("filepath_rel", pa.string()),
    ("section_ids",  pa.list_(pa.int16())),
])
secid_writer = pq.ParquetWriter(secid_path, secid_schema)

stats_rows = []
donor_rows = []
manifest_rows = []
fig_examples: dict = {}

np.random.seed(42)

for i, row in manifest.iterrows():
    fpath    = row["filepath_abs"]
    frel     = row["filepath_rel"]
    platform = row["platform"]
    factor   = float(row["to_microns_factor"]) if pd.notna(row["to_microns_factor"]) else 1.0

    mrow = {
        "filepath_rel":  frel,
        "n_sections":    None,
        "n_noise_cells": None,
        "dbscan_eps":    None,
        "phase4_error":  None,
    }

    coords = None
    raw_labels = None
    labels = None

    try:
        ad = anndata.read_h5ad(fpath, backed="r")
        coords = get_spatial_coords(ad) * factor

        eps = estimate_eps(coords)
        raw_labels = DBSCAN(
            eps=eps, min_samples=MIN_SAMPLES,
            algorithm="kd_tree", n_jobs=1
        ).fit_predict(coords)

        unique_raw, counts_raw = np.unique(raw_labels[raw_labels >= 0], return_counts=True)
        valid = unique_raw[counts_raw >= MIN_SECTION_CELLS]
        remap = {int(old): new for new, old in enumerate(valid)}

        labels = np.full(len(raw_labels), -1, dtype=np.int16)
        for old, new in remap.items():
            labels[raw_labels == old] = new

        n_sections = len(valid)
        n_noise = int((labels == -1).sum())
        mrow["n_sections"]    = n_sections
        mrow["n_noise_cells"] = n_noise
        mrow["dbscan_eps"]    = round(eps, 3)

        # build ListArray from a numpy buffer; avoids materialising a python int per cell
        values  = pa.array(labels, type=pa.int16())
        offsets = pa.array([0, len(labels)], type=pa.int32())
        list_arr = pa.ListArray.from_arrays(offsets, values)
        batch = pa.record_batch(
            {"filepath_rel": pa.array([frel]), "section_ids": list_arr},
            schema=secid_schema,
        )
        secid_writer.write_batch(batch)

        for sid in range(n_sections):
            mask = labels == sid
            pts = coords[mask]
            stats_rows.append({
                "filepath_rel": frel,
                "section_id":   sid,
                "n_cells":      int(mask.sum()),
                "bbox_x0":      float(pts[:, 0].min()),
                "bbox_y0":      float(pts[:, 1].min()),
                "bbox_x1":      float(pts[:, 0].max()),
                "bbox_y1":      float(pts[:, 1].max()),
                "cx_um":        float(pts[:, 0].mean()),
                "cy_um":        float(pts[:, 1].mean()),
            })

        obs_cols = list(ad.obs.columns)
        for dcol in DONOR_COLS:
            if dcol in obs_cols:
                donor_vals = ad.obs[dcol].astype(str).values
                for sid in range(n_sections):
                    mask = labels == sid
                    vals, cnts = np.unique(donor_vals[mask], return_counts=True)
                    for v, c in zip(vals, cnts):
                        donor_rows.append({
                            "filepath_rel": frel,
                            "section_id":   sid,
                            "donor_col":    dcol,
                            "donor_id":     v,
                            "n_cells":      int(c),
                        })
                break

        if platform not in fig_examples or (
            n_sections > 1 and fig_examples[platform][3] <= 1
        ):
            sub_idx = (np.random.choice(len(coords), 20_000, replace=False)
                       if len(coords) > 20_000 else np.arange(len(coords)))
            fig_examples[platform] = (frel, coords[sub_idx].copy(),
                                       labels[sub_idx].copy(), n_sections)

        ad.file.close()

    except Exception as e:
        mrow["phase4_error"] = str(e)
        empty_list = pa.ListArray.from_arrays(
            pa.array([0, 0], type=pa.int32()),
            pa.array([], type=pa.int16()),
        )
        batch = pa.record_batch(
            {"filepath_rel": pa.array([frel]), "section_ids": empty_list},
            schema=secid_schema,
        )
        secid_writer.write_batch(batch)

    manifest_rows.append(mrow)

    del coords, raw_labels, labels
    gc.collect()

    if (i + 1) % 100 == 0:
        print(f"  [{i+1}/{len(manifest)}] processed ...")

secid_writer.close()
print(f"\ndone. {len(manifest)} files processed.")
print(f"saved -> {secid_path}")

stats_df = pd.DataFrame(stats_rows)
stats_path = OUT_DIR / "section_stats.parquet"
stats_df.to_parquet(stats_path, index=False)
print(f"saved -> {stats_path}  ({len(stats_df):,} rows)")

if donor_rows:
    donor_df = pd.DataFrame(donor_rows)
    donor_path = OUT_DIR / "donor_mapping.parquet"
    donor_df.to_parquet(donor_path, index=False)
    print(f"saved -> {donor_path}  ({len(donor_df):,} rows)")
else:
    print("no donor columns found -- donor_mapping.parquet not written.")

phase4_df = pd.DataFrame(manifest_rows)
manifest_out = manifest.merge(phase4_df, on="filepath_rel", how="left")
manifest_out.to_parquet(MANIFEST_PATH, index=False)
print(f"updated manifest -> {MANIFEST_PATH}  ({len(manifest_out.columns)} columns)")

valid = phase4_df[phase4_df["phase4_error"].isna()]
print(f"\n-- section detection summary --")
print(f"  files processed:          {len(valid)}")
print(f"  files with errors:        {phase4_df['phase4_error'].notna().sum()}")
print(f"  total sections:           {valid['n_sections'].sum():.0f}")
print(f"  files with 1 section:     {(valid['n_sections'] == 1).sum()}")
print(f"  files with >1 section:    {(valid['n_sections'] > 1).sum()}")
print(f"  files with 0 sections:    {(valid['n_sections'] == 0).sum()}")
print(f"  mean sections per file:   {valid['n_sections'].mean():.2f}")
print(f"  max sections in one file: {valid['n_sections'].max():.0f}")
print()
print("-- sections per platform --")
merged = manifest_out[manifest_out["phase4_error"].isna()]
print(merged.groupby("platform")["n_sections"].agg(["mean", "max", "sum"]).round(1).to_string())

errors = phase4_df[phase4_df["phase4_error"].notna()]
if len(errors):
    print("\nerrors:")
    print(errors[["filepath_rel", "phase4_error"]].to_string())

selected = sorted(fig_examples.items())
n_plots = len(selected)
ncols = 3
nrows = (n_plots + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
axes = np.array(axes).flatten()

for ax_i, (plat, (frel, coords, labels, n_sec)) in enumerate(selected):
    ax = axes[ax_i]
    unique_s = np.unique(labels)
    cmap = cm.get_cmap("tab20", max(len(unique_s), 2))
    for j, sid in enumerate(unique_s):
        mask = labels == sid
        color = "lightgray" if sid == -1 else cmap(j)
        alpha = 0.3 if sid == -1 else 0.6
        lbl = "noise" if sid == -1 else f"sec {sid}"
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=[color], s=0.5, alpha=alpha, rasterized=True, label=lbl)
    ax.set_title(f"{plat}\n{Path(frel).name[:40]}\n{n_sec} section(s)", fontsize=8)
    ax.set_xlabel("x (um)", fontsize=7)
    ax.set_ylabel("y (um)", fontsize=7)
    ax.tick_params(labelsize=6)
    if n_sec <= 8:
        ax.legend(markerscale=4, fontsize=6, loc="upper right")

for ax in axes[n_plots:]:
    ax.set_visible(False)

plt.suptitle("phase 4 -- section detection examples (DBSCAN)", fontsize=11, y=1.01)
plt.tight_layout()
fig_path = FIG_DIR / "section_detection_examples.png"
fig.savefig(fig_path, dpi=120, bbox_inches="tight")
plt.close()
print(f"saved -> {fig_path}")
print("done.")
