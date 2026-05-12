"""phase 4 re-run on stereo_seq files only, using patched to_microns_factor values."""

import gc
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN


OUT_DIR       = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")
MANIFEST_PATH = OUT_DIR / "corpus_manifest.parquet"

EPS_NN_K          = 5
EPS_MULTIPLIER    = 5.0
MIN_SAMPLES       = 50
MIN_SECTION_CELLS = 500
EPS_SUBSAMPLE     = 10_000
DONOR_COLS        = ["donor_id", "sample_id", "sample"]

print("loading manifest ...")
manifest = pd.read_parquet(MANIFEST_PATH)
stereo = manifest[manifest["platform"] == "stereo_seq"].copy()
print(f"  {len(stereo)} stereo_seq files to reprocess\n")
print("factor breakdown:")
print(stereo.groupby("to_microns_factor").size().to_string())
print()


def get_spatial_coords(ad):
    for key in ("spatial", "X_spatial_coords", "spatial_coords"):
        if key in ad.obsm:
            return np.array(ad.obsm[key])[:, :2]
    if "center_x" in ad.obs.columns and "center_y" in ad.obs.columns:
        return np.column_stack([ad.obs["center_x"].values, ad.obs["center_y"].values])
    raise KeyError(f"no spatial coords. obsm keys: {list(ad.obsm.keys())}")


def estimate_eps(coords):
    sub = (coords[np.random.choice(len(coords), EPS_SUBSAMPLE, replace=False)]
           if len(coords) > EPS_SUBSAMPLE else coords)
    k = min(EPS_NN_K + 1, len(sub))
    nn = NearestNeighbors(n_neighbors=k, algorithm="kd_tree").fit(sub)
    d, _ = nn.kneighbors(sub)
    return max(float(np.median(d[:, -1])) * EPS_MULTIPLIER, 1.0)


new_secid_rows = []
new_stats_rows = []
new_donor_rows = []
new_mfst_rows = []

np.random.seed(42)

for i, (_, row) in enumerate(stereo.iterrows()):
    fpath  = row["filepath_abs"]
    frel   = row["filepath_rel"]
    factor = float(row["to_microns_factor"])

    mrow = {"filepath_rel": frel, "n_sections": None,
            "n_noise_cells": None, "dbscan_eps": None, "phase4_error": None}

    coords = raw_labels = labels = None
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
        mrow.update({"n_sections": n_sections, "n_noise_cells": n_noise,
                     "dbscan_eps": round(eps, 3)})

        new_secid_rows.append((frel, labels.copy()))

        for sid in range(n_sections):
            mask = labels == sid
            pts = coords[mask]
            new_stats_rows.append({
                "filepath_rel": frel, "section_id": sid,
                "n_cells": int(mask.sum()),
                "bbox_x0": float(pts[:, 0].min()), "bbox_y0": float(pts[:, 1].min()),
                "bbox_x1": float(pts[:, 0].max()), "bbox_y1": float(pts[:, 1].max()),
                "cx_um":   float(pts[:, 0].mean()), "cy_um":   float(pts[:, 1].mean()),
            })

        for dcol in DONOR_COLS:
            if dcol in ad.obs.columns:
                dvals = ad.obs[dcol].astype(str).values
                for sid in range(n_sections):
                    mask = labels == sid
                    vals, cnts = np.unique(dvals[mask], return_counts=True)
                    for v, c in zip(vals, cnts):
                        new_donor_rows.append({
                            "filepath_rel": frel, "section_id": sid,
                            "donor_col": dcol, "donor_id": v, "n_cells": int(c),
                        })
                break

        ad.file.close()

    except Exception as e:
        mrow["phase4_error"] = str(e)
        new_secid_rows.append((frel, np.array([], dtype=np.int16)))

    new_mfst_rows.append(mrow)
    del coords, raw_labels, labels
    gc.collect()

    if (i + 1) % 50 == 0:
        print(f"  [{i+1}/{len(stereo)}] processed ...")

print(f"\ndone processing {len(stereo)} stereo files.")

print("rebuilding section_ids.parquet ...")
old_secid = pd.read_parquet(OUT_DIR / "section_ids.parquet")
stereo_frels = set(stereo["filepath_rel"])

new_secid_dict = {frel: arr for frel, arr in new_secid_rows}

secid_schema = pa.schema([
    ("filepath_rel", pa.string()),
    ("section_ids",  pa.list_(pa.int16())),
])
with pq.ParquetWriter(OUT_DIR / "section_ids.parquet", secid_schema) as writer:
    for _, old_row in old_secid.iterrows():
        frel = old_row["filepath_rel"]
        if frel in new_secid_dict:
            arr = new_secid_dict[frel]
        else:
            arr = np.array(old_row["section_ids"], dtype=np.int16)

        values = pa.array(arr, type=pa.int16())
        offsets = pa.array([0, len(arr)], type=pa.int32())
        list_arr = pa.ListArray.from_arrays(offsets, values)
        batch = pa.record_batch(
            {"filepath_rel": pa.array([frel]), "section_ids": list_arr},
            schema=secid_schema,
        )
        writer.write_batch(batch)
print(f"saved -> {OUT_DIR / 'section_ids.parquet'}")

old_stats = pd.read_parquet(OUT_DIR / "section_stats.parquet")
old_stats = old_stats[~old_stats["filepath_rel"].isin(stereo_frels)]
new_stats = pd.concat([old_stats, pd.DataFrame(new_stats_rows)], ignore_index=True)
new_stats.to_parquet(OUT_DIR / "section_stats.parquet", index=False)
print(f"saved -> {OUT_DIR / 'section_stats.parquet'}  ({len(new_stats):,} rows)")

if (OUT_DIR / "donor_mapping.parquet").exists():
    old_donor = pd.read_parquet(OUT_DIR / "donor_mapping.parquet")
    old_donor = old_donor[~old_donor["filepath_rel"].isin(stereo_frels)]
else:
    old_donor = pd.DataFrame()
if new_donor_rows:
    new_donor = pd.concat([old_donor, pd.DataFrame(new_donor_rows)], ignore_index=True)
    new_donor.to_parquet(OUT_DIR / "donor_mapping.parquet", index=False)
    print(f"saved -> {OUT_DIR / 'donor_mapping.parquet'}  ({len(new_donor):,} rows)")

mfst_df = pd.DataFrame(new_mfst_rows).set_index("filepath_rel")
for col in ["n_sections", "n_noise_cells", "dbscan_eps", "phase4_error"]:
    manifest.loc[manifest["filepath_rel"].isin(stereo_frels), col] = \
        manifest.loc[manifest["filepath_rel"].isin(stereo_frels), "filepath_rel"].map(mfst_df[col])
manifest.to_parquet(MANIFEST_PATH, index=False)
print(f"updated manifest -> {MANIFEST_PATH}")

mfst_new = pd.DataFrame(new_mfst_rows)
valid = mfst_new[mfst_new["phase4_error"].isna()]
print(f"\n-- stereo-seq section detection (re-run) --")
print(f"  total sections:           {valid['n_sections'].sum():.0f}")
print(f"  files with 1 section:     {(valid['n_sections'] == 1).sum()}")
print(f"  files with >1 section:    {(valid['n_sections'] > 1).sum()}")
print(f"  files with 0 sections:    {(valid['n_sections'] == 0).sum()}")
print(f"  max sections in one file: {valid['n_sections'].max():.0f}")
print(f"  files with errors:        {mfst_new['phase4_error'].notna().sum()}")

errors = mfst_new[mfst_new["phase4_error"].notna()]
if len(errors):
    print("\nerrors:")
    print(errors[["filepath_rel", "phase4_error"]].to_string())
print("\ndone.")
