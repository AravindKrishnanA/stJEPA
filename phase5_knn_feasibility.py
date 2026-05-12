"""phase 5: density + knn feasibility. picks k and a max edge length cap."""

import yaml
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR   = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")
FIG_DIR   = OUT_DIR / "figures" / "phase_5"
GRAPH_DIR = FIG_DIR / "sample_knn_graphs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

K_VALUES              = [8, 16, 32, 64]
SECTIONS_PER_PLATFORM = 8
MAX_CELLS_PER_SECTION = 50_000
GRAPH_SAMPLE_SECTIONS = 10
np.random.seed(42)

print("loading manifests ...")
manifest  = pd.read_parquet(OUT_DIR / "corpus_manifest.parquet")
stats_df  = pd.read_parquet(OUT_DIR / "section_stats.parquet")
secids_df = pd.read_parquet(OUT_DIR / "section_ids.parquet")

secids_index = {row["filepath_rel"]: np.array(row["section_ids"], dtype=np.int16)
                for _, row in secids_df.iterrows()}

merged = stats_df.merge(
    manifest[["filepath_rel", "platform", "organism", "to_microns_factor", "filepath_abs",
              "filename_stem"]],
    on="filepath_rel"
)
print(f"  {len(merged)} total sections\n")


def get_spatial_coords(ad):
    for key in ("spatial", "X_spatial_coords", "spatial_coords"):
        if key in ad.obsm:
            return np.array(ad.obsm[key])[:, :2]
    if "center_x" in ad.obs.columns and "center_y" in ad.obs.columns:
        return np.column_stack([ad.obs["center_x"].values, ad.obs["center_y"].values])
    raise KeyError("no spatial coords")


# prefer mid-sized sections (5k-200k cells); fall back to anything if none fit.
sample_rows = []
for plat, grp in merged.groupby("platform"):
    mid = grp[(grp["n_cells"] >= 5_000) & (grp["n_cells"] <= 200_000)]
    if len(mid) == 0:
        mid = grp
    n = min(SECTIONS_PER_PLATFORM, len(mid))
    sample_rows.append(mid.sample(n, random_state=42))

sample_df = pd.concat(sample_rows, ignore_index=True)
print(f"sampled {len(sample_df)} sections across {sample_df['platform'].nunique()} platforms:")
print(sample_df.groupby("platform").size().to_string())
print()


records = []

for i, row in sample_df.iterrows():
    frel     = row["filepath_rel"]
    fpath    = row["filepath_abs"]
    sid      = int(row["section_id"])
    factor   = float(row["to_microns_factor"])
    platform = row["platform"]
    organism = row["organism"]
    stem     = row["filename_stem"]

    try:
        ad = anndata.read_h5ad(fpath, backed="r")
        all_coords = get_spatial_coords(ad) * factor
        ad.file.close()

        sec_labels = secids_index[frel]
        mask = sec_labels == sid
        coords = all_coords[mask]

        if len(coords) > MAX_CELLS_PER_SECTION:
            idx = np.random.choice(len(coords), MAX_CELLS_PER_SECTION, replace=False)
            coords = coords[idx]

        n_cells = len(coords)
        if n_cells < 10:
            continue

        k_max = max(K_VALUES) + 1
        nn = NearestNeighbors(n_neighbors=k_max, algorithm="kd_tree").fit(coords)
        dists, _ = nn.kneighbors(coords)

        x_span = float(coords[:, 0].max() - coords[:, 0].min())
        y_span = float(coords[:, 1].max() - coords[:, 1].min())
        area_mm2 = (x_span * y_span) / 1e6
        density = row["n_cells"] / area_mm2 if area_mm2 > 0 else np.nan

        rec = {
            "filepath_rel":    frel,
            "section_id":      sid,
            "platform":        platform,
            "organism":        organism,
            "n_cells":         row["n_cells"],
            "n_cells_used":    n_cells,
            "density_per_mm2": round(density, 2),
            "median_1nn_um":   round(float(np.median(dists[:, 1])), 2),
        }
        for k in K_VALUES:
            d_k = dists[:, k]
            rec[f"k{k}_p25_um"]    = round(float(np.percentile(d_k, 25)), 2)
            rec[f"k{k}_median_um"] = round(float(np.median(d_k)), 2)
            rec[f"k{k}_p75_um"]    = round(float(np.percentile(d_k, 75)), 2)
            rec[f"k{k}_p99_um"]    = round(float(np.percentile(d_k, 99)), 2)

        records.append(rec)
        print(f"  [{len(records):>2}] {platform:20s} | n={row['n_cells']:>7,} | "
              f"density={density:>8.1f}/mm2 | median_1nn={rec['median_1nn_um']:.1f}um")

    except Exception as e:
        print(f"  error {frel}: {e}")

print(f"\ncomputed stats for {len(records)} sections.")

density_df = pd.DataFrame(records)
density_df.to_parquet(OUT_DIR / "knn_density_stats.parquet", index=False)
print(f"saved -> {OUT_DIR / 'knn_density_stats.parquet'}")


TARGET_LOW, TARGET_HIGH = 50.0, 200.0
chosen_k = None
print("\n-- k selection (median of per-section p75 k-NN distance) --")
for k in K_VALUES:
    col = f"k{k}_p75_um"
    overall = float(density_df[col].median())
    in_range = (overall >= TARGET_LOW) and (overall <= TARGET_HIGH)
    marker = " <- chosen" if (chosen_k is None and in_range) else ""
    print(f"  k={k:>2}: overall median p75 = {overall:>7.1f} um  {marker}")
    if chosen_k is None and in_range:
        chosen_k = k

if chosen_k is None:
    chosen_k = 16
    print(f"  no k produced p75 in [{TARGET_LOW}, {TARGET_HIGH}] um -- defaulting to k=16")

print(f"\nchosen k = {chosen_k}")

p99_col = f"k{chosen_k}_p99_um"
plat_p99 = density_df.groupby("platform")[p99_col].median().round(1)
print("\n-- per-platform p99 edge length at chosen k --")
print(plat_p99.to_string())

cap_um = round(float(density_df[p99_col].quantile(0.95)), 1)
print(f"\n95th-pctile of p99 edge lengths across all sections: {cap_um:.1f} um -> d_max cap")


platforms = sorted(density_df["platform"].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(platforms)))
plat_col = dict(zip(platforms, colors))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for ax_i, k in enumerate(K_VALUES):
    ax = axes[ax_i]
    col = f"k{k}_median_um"
    for plat in platforms:
        sub = density_df[density_df["platform"] == plat][col].dropna()
        if len(sub) == 0:
            continue
        ax.hist(sub, bins=20, alpha=0.55, color=plat_col[plat], label=plat, density=True)
    ax.axvline(TARGET_LOW,  color="green", linestyle="--", linewidth=1, alpha=0.7, label="50 um")
    ax.axvline(TARGET_HIGH, color="red",   linestyle="--", linewidth=1, alpha=0.7, label="200 um")
    ax.set_xlabel("median k-th nn distance (um)", fontsize=10)
    ax.set_ylabel("section density", fontsize=10)
    ax.set_title(f"k = {k}" + (" <- chosen" if k == chosen_k else ""), fontsize=10,
                 fontweight="bold" if k == chosen_k else "normal")
    ax.legend(fontsize=7, ncol=2)

plt.suptitle("phase 5 -- k-th nn distance distributions by platform", fontsize=11)
plt.tight_layout()
fig.savefig(FIG_DIR / "knn_distance_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nsaved -> {FIG_DIR / 'knn_distance_distributions.png'}")


graph_sample = []
for plat in platforms:
    sub = density_df[density_df["platform"] == plat]
    if len(sub):
        mid = sub.iloc[(sub["n_cells_used"] - 10_000).abs().argsort()[:1]]
        graph_sample.append(mid.iloc[0])

print(f"\nbuilding knn graph visualisations for {len(graph_sample)} sections ...")

for rec in graph_sample:
    frel     = rec["filepath_rel"]
    sid      = int(rec["section_id"])
    factor   = float(merged.loc[merged["filepath_rel"] == frel, "to_microns_factor"].iloc[0])
    fpath    = str(merged.loc[merged["filepath_rel"] == frel, "filepath_abs"].iloc[0])
    platform = rec["platform"]
    stem     = str(merged.loc[merged["filepath_rel"] == frel, "filename_stem"].iloc[0])

    try:
        ad = anndata.read_h5ad(fpath, backed="r")
        all_coords = get_spatial_coords(ad) * factor
        ad.file.close()

        sec_labels = secids_index[frel]
        mask = sec_labels == sid
        coords = all_coords[mask]

        if len(coords) > 10_000:
            viz_idx = np.random.choice(len(coords), 10_000, replace=False)
            coords = coords[viz_idx]

        nn = NearestNeighbors(n_neighbors=chosen_k + 1, algorithm="kd_tree").fit(coords)
        dists, indices = nn.kneighbors(coords)
        edge_lengths = dists[:, 1:].ravel()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        ax1.scatter(coords[:, 0], coords[:, 1], s=1, c="steelblue", alpha=0.4, rasterized=True)
        n_show = min(2000, len(coords))
        for ci in np.random.choice(len(coords), n_show, replace=False):
            for nb in indices[ci, 1:]:
                d = dists[ci, list(indices[ci]).index(nb)]
                color = "red" if d > cap_um else "gray"
                ax1.plot([coords[ci, 0], coords[nb, 0]],
                         [coords[ci, 1], coords[nb, 1]],
                         c=color, alpha=0.08, linewidth=0.4)
        ax1.set_title(f"{platform} | k={chosen_k} knn graph\n{stem[:45]}", fontsize=8)
        ax1.set_xlabel("x (um)"); ax1.set_ylabel("y (um)")
        from matplotlib.lines import Line2D
        ax1.legend(handles=[Line2D([0], [0], color="red", label=f">cap ({cap_um:.0f}um)"),
                             Line2D([0], [0], color="gray", label="normal")],
                   fontsize=7)

        ax2.hist(edge_lengths, bins=60, color="steelblue", alpha=0.7, density=True)
        ax2.axvline(cap_um, color="red", linestyle="--", linewidth=1.2,
                    label=f"d_max cap = {cap_um:.0f} um")
        p99_val = np.percentile(edge_lengths, 99)
        ax2.axvline(p99_val, color="orange", linestyle=":", linewidth=1.2,
                    label=f"p99 = {p99_val:.0f} um")
        ax2.set_xlabel("edge length (um)"); ax2.set_ylabel("density")
        ax2.set_title(f"edge length distribution (k={chosen_k})", fontsize=9)
        ax2.legend(fontsize=8)

        plt.tight_layout()
        safe_stem = stem[:40].replace("/", "_")
        fig.savefig(GRAPH_DIR / f"{platform}_{safe_stem}.png", dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  saved graph -> {platform}_{safe_stem}.png  "
              f"(p99={p99_val:.0f}um, cap={cap_um:.0f}um)")

    except Exception as e:
        print(f"  error {frel}: {e}")


per_plat_p99 = {
    plat: round(float(density_df[density_df["platform"] == plat][p99_col].median()), 1)
    for plat in platforms
}

config = {
    "k": int(chosen_k),
    "d_max_um": float(cap_um),
    "k_selection_stats": {
        f"k{k}": {
            "overall_median_p75_um": round(float(density_df[f"k{k}_p75_um"].median()), 1),
            "overall_median_p99_um": round(float(density_df[f"k{k}_p99_um"].median()), 1),
        }
        for k in K_VALUES
    },
    "per_platform_median_p99_um": per_plat_p99,
    "sections_sampled": len(density_df),
}

cfg_path = OUT_DIR / "knn_config.yaml"
with open(cfg_path, "w") as f:
    yaml.dump(config, f, default_flow_style=False, sort_keys=False)
print(f"\nsaved -> {cfg_path}")

print("\n-- final config --")
print(f"  k        = {chosen_k}")
print(f"  d_max_um = {cap_um}")
print("\ndone.")
