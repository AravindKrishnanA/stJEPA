"""phase 6: classify per-file expression normalization state and collect qc stats."""

import json
import yaml
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as ss

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")
FIG_DIR = OUT_DIR / "figures" / "phase_6"
FIG_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_STATS_PATH = Path("/users/aiyer51/data_rsingh47/aiyer51/GeneJEPA/global_stats.json")

SAMPLE_N = 500
np.random.seed(42)

manifest = pd.read_parquet(OUT_DIR / "corpus_manifest.parquet")
manifest["obs_cols"] = manifest["obs_columns"].apply(
    lambda x: json.loads(x) if isinstance(x, str) else []
)
print(f"loaded manifest: {len(manifest)} files")
print(f"raw_source breakdown:\n{manifest['raw_source'].value_counts().to_string()}\n")


def dense_sample(mat, n=SAMPLE_N):
    n_rows = mat.shape[0]
    idx = np.linspace(0, n_rows - 1, min(n, n_rows), dtype=int)
    chunk = mat[idx, :]
    if ss.issparse(chunk):
        chunk = chunk.toarray()
    return chunk.astype(np.float32)


def is_integer_arr(arr, threshold=0.90):
    nonzero = arr[arr != 0]
    if len(nonzero) == 0:
        return True
    return float(np.mean(np.abs(nonzero - np.round(nonzero)) < 0.01)) >= threshold


def classify_state(adata, raw_src):
    if adata.layers and "counts" in adata.layers.keys():
        try:
            samp = dense_sample(adata.layers["counts"])
            if samp.min() >= 0 and is_integer_arr(samp):
                return "raw_in_layers", "integer counts in layers['counts']", "layers_counts"
        except Exception:
            pass

    if raw_src == "raw":
        try:
            samp = dense_sample(adata.X)
            xmin, xmax = float(samp.min()), float(samp.max())
            if xmin < -0.5:
                return "lognormed_zscored", f".X min={xmin:.2f} (z-scored; raw in adata.raw)", "raw_slot"
            if xmin >= 0 and xmax < 15.0:
                return "lognormed", f".X max={xmax:.3f} (lognormed; raw in adata.raw)", "raw_slot"
        except Exception:
            pass
        return "lognormed", "raw_source=raw; inferring .X is lognormed", "raw_slot"

    try:
        samp = dense_sample(adata.X)
    except Exception as e:
        return "unknown", f"failed to read .X: {e}", "X"

    xmin = float(samp.min())
    xmax = float(samp.max())

    if xmin < -0.5:
        return "lognormed_zscored", f".X min={xmin:.2f} (z-scored)", "X"

    if is_integer_arr(samp) and xmin >= 0:
        return "raw", f"integer counts; max={xmax:.0f}", "X"

    if xmin >= 0 and xmax < 15.0:
        row_sums = samp.sum(axis=1)
        cv = float(row_sums.std() / (row_sums.mean() + 1e-9))
        return "lognormed", f".X max={xmax:.2f}, row_sum_CV={cv:.3f}", "X"

    if xmin >= 0 and xmax < 100.0:
        row_sums = samp.sum(axis=1)
        cv = float(row_sums.std() / (row_sums.mean() + 1e-9))
        if cv < 0.15:
            return "lognormed", f".X max={xmax:.2f}, uniform row sums CV={cv:.3f}", "X"
        return "unknown", f".X min={xmin:.2f}, max={xmax:.2f}, CV={cv:.3f} -- ambiguous", "X"

    if xmin >= 0:
        row_sums = samp.sum(axis=1)
        cv = float(row_sums.std() / (row_sums.mean() + 1e-9))
        if cv > 0.25:
            return "raw", f"non-int but variable row sums CV={cv:.2f}, max={xmax:.0f}", "X"
        return "unknown", f"max={xmax:.0f}, low CV={cv:.3f} -- normalized float?", "X"

    return "unknown", f"min={xmin:.4f}, max={xmax:.4f}", "X"


def qc_stats(adata, state, expr_source):
    rec = {}

    for col in ("n_counts", "total_counts", "nCount_RNA", "nCounts"):
        if col in adata.obs.columns:
            vals = adata.obs[col].dropna().values.astype(float)
            if len(vals) > 0:
                rec.update({
                    "n_counts_source": col,
                    "mean_n_counts":   round(float(np.mean(vals)), 1),
                    "median_n_counts": round(float(np.median(vals)), 1),
                    "p5_n_counts":     round(float(np.percentile(vals, 5)), 1),
                    "p95_n_counts":    round(float(np.percentile(vals, 95)), 1),
                })
                break

    for col in ("n_genes", "n_genes_by_counts", "nFeature_RNA", "nFeatures"):
        if col in adata.obs.columns:
            vals = adata.obs[col].dropna().values.astype(float)
            if len(vals) > 0:
                rec.update({
                    "n_genes_source": col,
                    "mean_n_genes":   round(float(np.mean(vals)), 1),
                    "median_n_genes": round(float(np.median(vals)), 1),
                    "p5_n_genes":     round(float(np.percentile(vals, 5)), 1),
                    "p95_n_genes":    round(float(np.percentile(vals, 95)), 1),
                })
                break

    if "mean_n_genes" not in rec or "mean_n_counts" not in rec:
        try:
            if expr_source == "raw_slot" and adata.raw is not None:
                mat = adata.raw.X
            elif expr_source == "layers_counts" and adata.layers and "counts" in adata.layers.keys():
                mat = adata.layers["counts"]
            else:
                mat = adata.X

            samp = dense_sample(mat)
            n_genes_s = (samp > 0).sum(axis=1).astype(float)
            n_counts_s = samp.sum(axis=1).astype(float)

            if "mean_n_genes" not in rec:
                rec.update({
                    "n_genes_source": "computed_sample",
                    "mean_n_genes":   round(float(n_genes_s.mean()), 1),
                    "median_n_genes": round(float(np.median(n_genes_s)), 1),
                    "p5_n_genes":     round(float(np.percentile(n_genes_s, 5)), 1),
                    "p95_n_genes":    round(float(np.percentile(n_genes_s, 95)), 1),
                })
            if "mean_n_counts" not in rec:
                rec.update({
                    "n_counts_source": "computed_sample",
                    "mean_n_counts":   round(float(n_counts_s.mean()), 1),
                    "median_n_counts": round(float(np.median(n_counts_s)), 1),
                    "p5_n_counts":     round(float(np.percentile(n_counts_s, 5)), 1),
                    "p95_n_counts":    round(float(np.percentile(n_counts_s, 95)), 1),
                })
        except Exception:
            pass

    return rec


records = []
n_total = len(manifest)

for loop_i, (_, row) in enumerate(manifest.iterrows()):
    fpath    = row["filepath_abs"]
    frel     = row["filepath_rel"]
    platform = row["platform"]
    organism = row["organism"]
    n_cells  = int(row.get("n_obs", row.get("n_cells", 0)) or 0)
    n_vars   = int(row.get("n_vars", 0) or 0)
    raw_src  = row.get("raw_source", "X")

    if raw_src == "drop":
        records.append({
            "filepath_rel": frel, "platform": platform, "organism": organism,
            "n_cells": n_cells, "n_vars": n_vars,
            "norm_state": "drop", "norm_note": "raw_source=drop from phase 1",
            "expr_source": "none",
        })
        continue

    try:
        adata = anndata.read_h5ad(fpath, backed="r")
        state, note, expr_src = classify_state(adata, raw_src)
        qc = qc_stats(adata, state, expr_src)
        adata.file.close()
        rec = {
            "filepath_rel": frel, "platform": platform, "organism": organism,
            "n_cells": n_cells, "n_vars": n_vars,
            "norm_state": state, "norm_note": note, "expr_source": expr_src,
            **qc,
        }
    except Exception as e:
        rec = {
            "filepath_rel": frel, "platform": platform, "organism": organism,
            "n_cells": n_cells, "n_vars": n_vars,
            "norm_state": "error", "norm_note": str(e)[:200], "expr_source": "unknown",
        }

    records.append(rec)
    n_done = loop_i + 1
    if n_done % 200 == 0 or n_done <= 5:
        print(f"  [{n_done:>4}/{n_total}] {platform:20s} | {rec['norm_state']:22s} | {rec['norm_note'][:55]}")

print(f"\nprocessed {len(records)} files.")

norm_df = pd.DataFrame(records)
norm_df.to_parquet(OUT_DIR / "normalization_states.parquet", index=False)
print(f"saved -> normalization_states.parquet")


print("\n-- state breakdown --")
print(norm_df.groupby("norm_state").agg(
    n_files=("filepath_rel", "count"),
    n_cells=("n_cells", "sum"),
).sort_values("n_files", ascending=False).to_string())

print("\n-- state by platform --")
print(norm_df.groupby(["platform", "norm_state"]).size().unstack(fill_value=0).to_string())


palette = {
    "raw": "#4CAF50", "raw_in_layers": "#8BC34A",
    "lognormed": "#2196F3", "lognormed_zscored": "#9C27B0",
    "drop": "#9E9E9E", "unknown": "#FF5722", "error": "#F44336",
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
data = norm_df["norm_state"].value_counts()
colors = [palette.get(s, "#607D8B") for s in data.index]
bars = ax.bar(range(len(data)), data.values, color=colors, edgecolor="white")
ax.set_xticks(range(len(data)))
ax.set_xticklabels(data.index, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("number of files")
ax.set_title("normalization state -- file counts")
for bar, val in zip(bars, data.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
            str(val), ha="center", va="bottom", fontsize=8)

ax = axes[1]
data_cells = norm_df.groupby("norm_state")["n_cells"].sum().sort_values(ascending=False)
colors = [palette.get(s, "#607D8B") for s in data_cells.index]
bars = ax.bar(range(len(data_cells)), data_cells.values / 1e6, color=colors, edgecolor="white")
ax.set_xticks(range(len(data_cells)))
ax.set_xticklabels(data_cells.index, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("millions of cells")
ax.set_title("normalization state -- cell counts")
for bar, val in zip(bars, data_cells.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{val/1e6:.1f}M", ha="center", va="bottom", fontsize=8)

plt.suptitle("phase 6 -- normalization state classification", fontsize=11)
plt.tight_layout()
fig.savefig(FIG_DIR / "normalization_state_breakdown.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nsaved -> {FIG_DIR / 'normalization_state_breakdown.png'}")

qc_df = norm_df[
    norm_df["norm_state"].isin(["raw", "raw_in_layers", "lognormed", "lognormed_zscored"])
    & norm_df["median_n_genes"].notna()
].copy()

if len(qc_df) > 0:
    platforms = sorted(qc_df["platform"].unique())
    colors_plat = plt.cm.tab10(np.linspace(0, 1, len(platforms)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, col, ylabel in zip(
        axes,
        ["median_n_genes", "median_n_counts"],
        ["median detected genes / cell (per file)", "median transcript count / cell (per file)"],
    ):
        data_by_plat = [qc_df[qc_df["platform"] == p][col].dropna().values for p in platforms]
        bp = ax.boxplot(data_by_plat, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 1.5})
        for patch, c in zip(bp["boxes"], colors_plat):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(platforms) + 1))
        ax.set_xticklabels(platforms, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")

    axes[0].set_title("detected genes per cell")
    axes[1].set_title("transcript counts per cell")
    plt.suptitle("phase 6 -- expression qc by platform", fontsize=11)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "expression_qc_per_platform.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {FIG_DIR / 'expression_qc_per_platform.png'}")

states_present = [s for s in ["raw", "raw_in_layers", "lognormed", "lognormed_zscored"]
                  if s in norm_df["norm_state"].values]
state_qc = norm_df[norm_df["median_n_genes"].notna() & norm_df["norm_state"].isin(states_present)]

if len(state_qc) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, ylabel in zip(
        axes,
        ["median_n_genes", "median_n_counts"],
        ["median detected genes / cell", "median transcript count / cell"],
    ):
        data_by_state = [state_qc[state_qc["norm_state"] == s][col].dropna().values
                         for s in states_present]
        bp = ax.boxplot(data_by_state, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 1.5})
        for patch, s in zip(bp["boxes"], states_present):
            patch.set_facecolor(palette.get(s, "#607D8B")); patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(states_present) + 1))
        ax.set_xticklabels(states_present, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
    plt.suptitle("phase 6 -- qc metrics by normalization state", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "qc_by_state.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {FIG_DIR / 'qc_by_state.png'}")


with open(GLOBAL_STATS_PATH) as f:
    global_stats = json.load(f)

gj_mean = float(global_stats["mean"])
gj_std = float(global_stats["std"])
print(f"\ngenejepa global stats (Tahoe-100M): mean={gj_mean:.4f}, std={gj_std:.4f}")

trainable = norm_df[norm_df["norm_state"].isin(
    ["raw", "raw_in_layers", "lognormed", "lognormed_zscored"]
)]

state_summary = {
    k: {"n_files": int(v["n_files"]), "n_cells": int(v["n_cells"])}
    for k, v in norm_df.groupby("norm_state").agg(
        n_files=("filepath_rel", "count"), n_cells=("n_cells", "sum")
    ).to_dict(orient="index").items()
}

config = {
    "target_normalization": "raw -> normalize_total(target_sum=1e4) -> log1p -> z_score",
    "z_score_scope": "per_file",
    "genejepa_global_mean": round(gj_mean, 6),
    "genejepa_global_std":  round(gj_std, 6),
    "tokenization_convention": "detected_only",
    "min_detected_genes_per_cell": 10,
    "pipeline_steps_by_state": {
        "raw":               "normalize_total -> log1p -> z_score",
        "raw_in_layers":     "use layers['counts'] -> normalize_total -> log1p -> z_score",
        "lognormed":         "z_score only (.X already normalize_total + log1p)",
        "lognormed_zscored": "pass through (already at target state)",
        "drop":              "excluded from training",
        "unknown":           "manual review required before training",
    },
    "normalization_state_summary": state_summary,
    "trainable_files": int(len(trainable)),
    "trainable_cells": int(trainable["n_cells"].sum()),
    "excluded_drop":   int((norm_df["norm_state"] == "drop").sum()),
    "unknown_error":   int(norm_df["norm_state"].isin(["unknown", "error"]).sum()),
}

cfg_path = OUT_DIR / "tokenization_config.yaml"
with open(cfg_path, "w") as f:
    yaml.dump(config, f, default_flow_style=False, sort_keys=False)
print(f"saved -> {cfg_path}")

print("\n-- final summary --")
print(f"  trainable files : {config['trainable_files']}")
print(f"  trainable cells : {config['trainable_cells']:,}")
print(f"  excluded (drop) : {config['excluded_drop']}")
print(f"  unknown / error : {config['unknown_error']}")
print("\ndone.")
