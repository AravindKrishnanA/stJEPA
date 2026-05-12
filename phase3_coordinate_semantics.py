"""phase 3: coordinate semantics. extract spatial coord stats and assign to_microns_factor."""

import re
import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd


STJEPA_ARTIFACTS = Path("/users/aiyer51/data_rsingh47/ajain181/stJEPA/artifacts")
OUT_DIR          = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")

MANIFEST_PATH = STJEPA_ARTIFACTS / "corpus_manifest.parquet"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# multiply native coords by to_microns_factor to get microns
PLATFORM_BASE_RULES = {
    "xenium_10x":       ("microns", 1.0),
    "xenium_sodb":      ("microns", 1.0),
    "vizgen_merfish":   ("microns", 1.0),
    "cosmx_nanostring": ("microns", 1.0),
    "stereo_seq":       ("bins",   50.0),
    "cellxgene_mixed":  ("microns", 1.0),
}

SCALE_KEY_PATTERNS = re.compile(
    r"(scale|pixel|micron|um|resolution|bin_size|binsize|spot_diameter)", re.IGNORECASE
)


def infer_stereo_bin_size(ad: anndata.AnnData, filename: str) -> float:
    for key, val in ad.uns.items():
        if SCALE_KEY_PATTERNS.search(key):
            try:
                v = float(val)
                if 1.0 <= v <= 500.0:
                    return v
            except (TypeError, ValueError):
                pass

    m = re.search(r"bin(\d+)", filename, re.IGNORECASE)
    if m:
        return float(m.group(1))

    return 50.0


def get_spatial_coords(ad: anndata.AnnData) -> np.ndarray:
    if "spatial" in ad.obsm:
        return np.array(ad.obsm["spatial"])
    for key in ("X_spatial_coords", "spatial_coords"):
        if key in ad.obsm:
            return np.array(ad.obsm[key])
    if "center_x" in ad.obs.columns and "center_y" in ad.obs.columns:
        return np.column_stack([ad.obs["center_x"].values, ad.obs["center_y"].values])
    raise KeyError(f"no spatial coordinates found. obsm keys: {list(ad.obsm.keys())}")


def find_scale_uns(ad: anndata.AnnData) -> dict:
    found = {}
    for key, val in ad.uns.items():
        if SCALE_KEY_PATTERNS.search(key):
            try:
                found[key] = val if not isinstance(val, np.ndarray) else val.tolist()
            except Exception:
                found[key] = str(val)
    return found


print("loading manifest ...")
manifest = pd.read_parquet(MANIFEST_PATH)
print(f"  {len(manifest)} files\n")

records = []

for i, row in manifest.iterrows():
    fpath    = row["filepath_abs"]
    platform = row["platform"]
    fname    = row["filename_stem"]

    result = {
        "filepath_rel":      row["filepath_rel"],
        "x_min": None, "x_max": None, "x_range": None, "x_median": None,
        "y_min": None, "y_max": None, "y_range": None, "y_median": None,
        "coord_unit_native": None,
        "to_microns_factor": None,
        "bin_size_source":   None,
        "scale_uns_found":   None,
        "phase3_flag":       None,
        "phase3_error":      None,
    }

    try:
        ad = anndata.read_h5ad(fpath, backed="r")
        coords = get_spatial_coords(ad)

        result["x_min"]    = float(coords[:, 0].min())
        result["x_max"]    = float(coords[:, 0].max())
        result["x_range"]  = float(coords[:, 0].max() - coords[:, 0].min())
        result["x_median"] = float(np.median(coords[:, 0]))
        result["y_min"]    = float(coords[:, 1].min())
        result["y_max"]    = float(coords[:, 1].max())
        result["y_range"]  = float(coords[:, 1].max() - coords[:, 1].min())
        result["y_median"] = float(np.median(coords[:, 1]))

        scale_uns = find_scale_uns(ad)
        result["scale_uns_found"] = json.dumps(scale_uns) if scale_uns else None

        unit, factor = PLATFORM_BASE_RULES.get(platform, ("unknown", None))

        if platform == "stereo_seq":
            factor = infer_stereo_bin_size(ad, fname)
            if any(SCALE_KEY_PATTERNS.search(k) for k in ad.uns):
                result["bin_size_source"] = "uns"
            elif re.search(r"bin(\d+)", fname, re.IGNORECASE):
                result["bin_size_source"] = "filename"
            else:
                result["bin_size_source"] = "default_50"

        if platform == "cellxgene_mixed":
            result["phase3_flag"] = "platform_unresolved_1C"

        result["coord_unit_native"] = unit
        result["to_microns_factor"] = factor

        ad.file.close()

    except Exception as e:
        result["phase3_error"] = str(e)

    records.append(result)

    if (i + 1) % 200 == 0:
        print(f"  [{i+1}/{len(manifest)}] processed ...")

print(f"\ndone. {len(records)} files processed.")

phase3_df = pd.DataFrame(records)
manifest_out = manifest.merge(phase3_df, on="filepath_rel", how="left")

out_path = OUT_DIR / "phase3_manifest.parquet"
manifest_out.to_parquet(out_path, index=False)
print(f"saved -> {out_path}")

print("\n-- coordinate unit breakdown --")
print(manifest_out.groupby(["platform", "coord_unit_native", "to_microns_factor"]).size().to_string())

stereo = manifest_out[manifest_out["platform"] == "stereo_seq"]
print(f"\n-- stereo-seq bin size source --")
print(stereo["bin_size_source"].value_counts().to_string())

errors = manifest_out[manifest_out["phase3_error"].notna()]
print(f"\nfiles with errors: {len(errors)}")
if len(errors):
    print(errors[["filepath_rel", "phase3_error"]].to_string())

rules_path = OUT_DIR / "coord_conversion_rules.py"
rules_path.write_text('''\
"""phase 3 coordinate conversion rules. multiply native coords by to_microns_factor."""

PLATFORM_TO_MICRON_FACTOR = {
    "xenium_10x":       1.0,
    "xenium_sodb":      1.0,
    "vizgen_merfish":   1.0,
    "cosmx_nanostring": 1.0,
    "stereo_seq":       None,
    "cellxgene_mixed":  1.0,
}


def get_micron_factor(platform: str, filepath_rel: str, manifest_df) -> float:
    if platform != "stereo_seq":
        return PLATFORM_TO_MICRON_FACTOR[platform]
    row = manifest_df[manifest_df["filepath_rel"] == filepath_rel]
    if row.empty or row["to_microns_factor"].isna().all():
        return 50.0
    return float(row["to_microns_factor"].iloc[0])
''')
print(f"saved -> {rules_path}")
