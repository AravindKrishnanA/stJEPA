"""phase 7: per-section moran's i on top pcs, plus umap+leiden spatial scatter."""

import gc
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scipy.sparse as ss
from sklearn.neighbors import NearestNeighbors

import scanpy as sc
sc.settings.verbosity = 0

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")
FIG_DIR = OUT_DIR / "figures" / "phase_7"
SEC_DIR = FIG_DIR / "sampled_sections"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEC_DIR.mkdir(parents=True, exist_ok=True)

SECTIONS_PER_COMBO = 3
MAX_CELLS          = 50_000
N_PCS              = 50
KNN_K              = 16
MORANS_PCS         = 5
np.random.seed(42)

manifest   = pd.read_parquet(OUT_DIR / "corpus_manifest.parquet")
sec_stats  = pd.read_parquet(OUT_DIR / "section_stats.parquet")
sec_ids_df = pd.read_parquet(OUT_DIR / "section_ids.parquet")
norm_df    = pd.read_parquet(OUT_DIR / "normalization_states.parquet")

secids_index = {
    row["filepath_rel"]: np.array(row["section_ids"], dtype=np.int16)
    for _, row in sec_ids_df.iterrows()
}

TRAINABLE = {"raw", "raw_in_layers", "lognormed", "lognormed_zscored"}
trainable_rels = set(norm_df[norm_df["norm_state"].isin(TRAINABLE)]["filepath_rel"])

norm_lookup = dict(zip(norm_df["filepath_rel"], norm_df["norm_state"]))

merged = sec_stats.merge(
    manifest[["filepath_rel", "platform", "organism", "tissue_label",
              "filepath_abs", "filename_stem", "to_microns_factor"]],
    on="filepath_rel",
)
merged = merged[merged["filepath_rel"].isin(trainable_rels)].copy()
print(f"trainable sections: {len(merged)}")
print(f"combos (platform x organism x tissue): "
      f"{merged.groupby(['platform','organism','tissue_label']).ngroups}")


def get_spatial_coords(ad):
    for key in ("spatial", "X_spatial_coords", "spatial_coords"):
        if key in ad.obsm:
            return np.array(ad.obsm[key])[:, :2]
    if "center_x" in ad.obs.columns and "center_y" in ad.obs.columns:
        return np.column_stack([ad.obs["center_x"].values, ad.obs["center_y"].values])
    raise KeyError("no spatial coordinates found")


def build_spatial_weights(coords, k=KNN_K):
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="kd_tree").fit(coords)
    dists, indices = nn.kneighbors(coords)
    n = len(coords)
    rows = np.repeat(np.arange(n), k)
    cols = indices[:, 1:].ravel()
    W = ss.csr_matrix((np.ones(n * k, dtype=np.float32), (rows, cols)), shape=(n, n))
    row_sums = np.array(W.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    W = ss.diags(1.0 / row_sums) @ W
    return W


def morans_i(values, W):
    z = values - values.mean()
    denom = float(z @ z)
    if denom == 0:
        return 0.0
    n = len(z)
    S0 = float(W.sum())
    return (n / S0) * float(z @ (W @ z)) / denom


def normalize_for_pca(adata, state):
    if state == "raw_in_layers":
        X = adata.layers["counts"]
        ad2 = anndata.AnnData(X=X.copy() if ss.issparse(X) else X.copy(),
                              var=adata.var.copy())
        sc.pp.normalize_total(ad2, target_sum=1e4)
        sc.pp.log1p(ad2)
        return ad2

    if state == "raw":
        ad2 = anndata.AnnData(
            X=adata.X.copy() if ss.issparse(adata.X) else adata.X.copy(),
            var=adata.var.copy()
        )
        sc.pp.normalize_total(ad2, target_sum=1e4)
        sc.pp.log1p(ad2)
        return ad2

    if state in ("lognormed", "lognormed_zscored"):
        return anndata.AnnData(
            X=adata.X.copy() if ss.issparse(adata.X) else adata.X.copy(),
            var=adata.var.copy()
        )

    if adata.raw is not None:
        ad2 = anndata.AnnData(X=adata.raw.X.copy(), var=adata.raw.var.copy())
        sc.pp.normalize_total(ad2, target_sum=1e4)
        sc.pp.log1p(ad2)
        return ad2

    raise ValueError(f"cannot normalize state={state!r}")


sample_rows = []
for (plat, org, tissue), grp in merged.groupby(["platform", "organism", "tissue_label"]):
    mid = grp[(grp["n_cells"] >= 5_000) & (grp["n_cells"] <= 50_000)]
    if len(mid) == 0:
        mid = grp
    n = min(SECTIONS_PER_COMBO, len(mid))
    sample_rows.append(mid.sample(n, random_state=42))

sample_df = pd.concat(sample_rows, ignore_index=True)
print(f"\nsampled {len(sample_df)} sections across "
      f"{sample_df['platform'].nunique()} platforms:")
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
    tissue   = row["tissue_label"]
    stem     = row["filename_stem"]
    state    = norm_lookup.get(frel, "raw")

    label = f"{platform} | {tissue} | {organism} | s{sid}"
    print(f"[{len(records)+1:>3}/{len(sample_df)}] {label}")

    try:
        ad_full = anndata.read_h5ad(fpath, backed="r")
        all_coords = get_spatial_coords(ad_full) * factor
        sec_labels = secids_index[frel]
        mask = sec_labels == sid
        cell_idx = np.where(mask)[0]

        if len(cell_idx) > MAX_CELLS:
            cell_idx = np.random.choice(cell_idx, MAX_CELLS, replace=False)
            cell_idx.sort()

        coords = all_coords[cell_idx]

        X_sec = ad_full.X[cell_idx, :]
        if ss.issparse(X_sec):
            X_sec = X_sec.tocsr()

        ad_sec = anndata.AnnData(
            X=X_sec,
            obs=ad_full.obs.iloc[cell_idx].copy().reset_index(drop=True),
            var=ad_full.var.copy(),
        )

        if state == "raw_in_layers" and ad_full.layers and "counts" in ad_full.layers.keys():
            ad_sec.layers["counts"] = ad_full.layers["counts"][cell_idx, :]
        if state == "lognormed" and ad_full.raw is not None:
            try:
                ad_sec.raw = ad_full.raw
            except Exception:
                pass

        ad_full.file.close()

        ad_pca = normalize_for_pca(ad_sec, state)

        n_genes = ad_pca.n_vars
        if n_genes > 2000:
            sc.pp.highly_variable_genes(ad_pca, n_top_genes=2000, flavor="seurat")
            ad_pca = ad_pca[:, ad_pca.var["highly_variable"]].copy()

        n_comps = min(N_PCS, ad_pca.n_obs - 1, ad_pca.n_vars - 1)
        sc.tl.pca(ad_pca, n_comps=n_comps, svd_solver="randomized")

        W = build_spatial_weights(coords, k=KNN_K)
        n_pc_use = min(MORANS_PCS, n_comps)
        pc_scores = ad_pca.obsm["X_pca"][:, :n_pc_use]
        mi_per_pc = [morans_i(pc_scores[:, j], W) for j in range(n_pc_use)]
        mi_mean = float(np.mean(mi_per_pc))
        mi_max = float(np.max(mi_per_pc))

        print(f"        n_cells={len(cell_idx):,}, n_genes_used={ad_pca.n_vars}, "
              f"moran's i (mean top-{n_pc_use} pcs) = {mi_mean:.3f}, max = {mi_max:.3f}")

        records.append({
            "filepath_rel":  frel,
            "section_id":    sid,
            "platform":      platform,
            "organism":      organism,
            "tissue_label":  tissue,
            "n_cells_used":  len(cell_idx),
            "n_genes_used":  ad_pca.n_vars,
            "norm_state":    state,
            "morans_i_mean": round(mi_mean, 4),
            "morans_i_max":  round(mi_max, 4),
            **{f"morans_i_pc{j+1}": round(mi_per_pc[j], 4) for j in range(n_pc_use)},
        })

        try:
            sc.pp.neighbors(ad_pca, n_neighbors=15, use_rep="X_pca")
            sc.tl.leiden(ad_pca, resolution=0.5)
            sc.tl.umap(ad_pca)

            n_clusters = ad_pca.obs["leiden"].nunique()
            cmap = plt.cm.get_cmap("tab20", n_clusters)
            cluster_ids = ad_pca.obs["leiden"].astype(int).values
            colors = cmap(cluster_ids / max(n_clusters - 1, 1))

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

            umap_coords = ad_pca.obsm["X_umap"]
            ax1.scatter(umap_coords[:, 0], umap_coords[:, 1],
                        c=colors, s=1, alpha=0.5, rasterized=True)
            ax1.set_xlabel("umap 1"); ax1.set_ylabel("umap 2")
            ax1.set_title(f"umap (leiden, {n_clusters} clusters)", fontsize=9)

            ax2.scatter(coords[:, 0], coords[:, 1],
                        c=colors, s=1, alpha=0.5, rasterized=True)
            ax2.set_xlabel("x (um)"); ax2.set_ylabel("y (um)")
            ax2.set_title(f"spatial  |  moran's i = {mi_mean:.3f}", fontsize=9)

            plt.suptitle(f"{platform} | {tissue} | {organism} | "
                         f"n={len(cell_idx):,} | s{sid}", fontsize=9)
            plt.tight_layout()

            safe_stem = stem[:35].replace("/", "_")
            fname = f"{platform}_{safe_stem}_s{sid}.png"
            fig.savefig(SEC_DIR / fname, dpi=120, bbox_inches="tight")
            plt.close()
        except Exception as ue:
            print(f"        umap/leiden failed: {ue}")

    except Exception as e:
        print(f"        error: {e}")
        records.append({
            "filepath_rel": frel, "section_id": sid,
            "platform": platform, "organism": organism, "tissue_label": tissue,
            "norm_state": state, "morans_i_mean": np.nan, "morans_i_max": np.nan,
            "error": str(e)[:200],
        })

    del ad_sec, ad_pca
    gc.collect()

print(f"\nprocessed {len(records)} sections.")

autocorr_df = pd.DataFrame(records)
autocorr_df.to_parquet(OUT_DIR / "spatial_autocorrelation.parquet", index=False)
print(f"saved -> spatial_autocorrelation.parquet")


valid = autocorr_df[autocorr_df["morans_i_mean"].notna()]
print("\n-- moran's i by platform --")
print(valid.groupby("platform")["morans_i_mean"].describe(
    percentiles=[.25, .5, .75]).round(3).to_string())

print("\n-- extreme sections --")
print("top 5 (strongest spatial signal):")
print(valid.nlargest(5, "morans_i_mean")[
    ["platform", "tissue_label", "organism", "n_cells_used", "morans_i_mean"]
].to_string(index=False))
print("\nbottom 5 (weakest spatial signal):")
print(valid.nsmallest(5, "morans_i_mean")[
    ["platform", "tissue_label", "organism", "n_cells_used", "morans_i_mean"]
].to_string(index=False))


platforms = sorted(valid["platform"].unique())
colors_plat = dict(zip(platforms, plt.cm.tab10(np.linspace(0, 1, len(platforms)))))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
data_by_plat = [valid[valid["platform"] == p]["morans_i_mean"].dropna().values
                for p in platforms]
bp = ax.boxplot(data_by_plat, patch_artist=True,
                medianprops={"color": "black", "linewidth": 1.5})
for patch, p in zip(bp["boxes"], platforms):
    patch.set_facecolor(colors_plat[p]); patch.set_alpha(0.7)
ax.set_xticks(range(1, len(platforms) + 1))
ax.set_xticklabels(platforms, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("moran's i (mean, top-5 pcs)")
ax.set_title("spatial autocorrelation by platform")
ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

ax = axes[1]
for p in platforms:
    vals = valid[valid["platform"] == p]["morans_i_mean"].dropna().values
    if len(vals):
        ax.hist(vals, bins=20, alpha=0.55, color=colors_plat[p], label=p, density=True)
ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
ax.set_xlabel("moran's i (mean, top-5 pcs)")
ax.set_ylabel("density")
ax.set_title("distribution of spatial autocorrelation")
ax.legend(fontsize=8, ncol=2)

plt.suptitle("phase 7 -- moran's i across sampled sections", fontsize=10)
plt.tight_layout()
fig.savefig(FIG_DIR / "morans_i_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nsaved -> {FIG_DIR / 'morans_i_distribution.png'}")

tissues = sorted(valid["tissue_label"].unique())
if len(tissues) > 1:
    fig, ax = plt.subplots(figsize=(10, 4))
    data_by_tissue = [valid[valid["tissue_label"] == t]["morans_i_mean"].dropna().values
                      for t in tissues]
    bp = ax.boxplot(data_by_tissue, patch_artist=True,
                    medianprops={"color": "black", "linewidth": 1.5})
    for patch in bp["boxes"]:
        patch.set_facecolor("#5C85D6"); patch.set_alpha(0.7)
    ax.set_xticks(range(1, len(tissues) + 1))
    ax.set_xticklabels(tissues, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("moran's i (mean, top-5 pcs)")
    ax.set_title("spatial autocorrelation by tissue")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "morans_i_by_tissue.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved -> {FIG_DIR / 'morans_i_by_tissue.png'}")

print("\ndone.")
