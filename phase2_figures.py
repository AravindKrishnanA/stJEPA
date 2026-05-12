"""phase 2 figures: vocab coverage, genejepa init coverage, homolog retention."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT_DIR = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")
FIG_DIR = OUT_DIR / "figures" / "phase_2"
FIG_DIR.mkdir(parents=True, exist_ok=True)

manifest = pd.read_parquet(OUT_DIR / "corpus_manifest_with_coverage.parquet")
with open(OUT_DIR / "init_coverage_report.json") as f:
    init_report = json.load(f)


def infer_mapping_strategy(row) -> str:
    org = str(row["organism"]) if pd.notna(row["organism"]) else "unknown"
    ecol = str(row["ensembl_col"]) if pd.notna(row["ensembl_col"]) else None
    has_ecol = bool(ecol and ecol not in ("nan", "None", ""))

    if has_ecol:
        if org == "mouse":
            return "ensembl_col_mouse2human"
        return "ensembl_col_direct"
    if org == "mouse":
        return "symbol_mouse2human"
    if org == "drosophila":
        return "symbol_fly2human"
    return "unmapped"


manifest["mapping_strategy"] = manifest.apply(infer_mapping_strategy, axis=1)

log_cols = [
    "filepath_rel", "organism", "platform", "has_ensembl_id", "ensembl_col",
    "mapping_strategy", "n_vars_total", "n_vars_mapped", "n_vars_with_embedding",
    "vocab_coverage", "embedding_coverage",
]
log_df = manifest[log_cols].copy()
log_path = OUT_DIR / "homolog_mapping_log.parquet"
log_df.to_parquet(log_path, index=False)
print(f"saved homolog_mapping_log.parquet ({len(log_df)} rows) -> {log_path}")

print("\n-- mapping strategy breakdown --")
print(log_df.groupby("mapping_strategy").agg(
    n_files=("filepath_rel", "count"),
    mean_coverage=("embedding_coverage", "mean"),
).round(3).to_string())


org_stats = manifest.groupby("organism").agg(
    n_files=("filepath_rel", "count"),
    mean_coverage=("embedding_coverage", "mean"),
    median_coverage=("embedding_coverage", "median"),
).sort_values("mean_coverage", ascending=False)

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
bars = ax.barh(
    org_stats.index, org_stats["mean_coverage"] * 100,
    color=colors[: len(org_stats)], edgecolor="white", height=0.6
)
for bar, (_, row) in zip(bars, org_stats.iterrows()):
    ax.text(
        bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
        f"{row['mean_coverage']:.1%}  (n={int(row['n_files'])})",
        va="center", fontsize=9,
    )
ax.set_xlabel("mean embedding coverage (%)", fontsize=11)
ax.set_title("gene vocabulary coverage by organism", fontsize=11)
ax.set_xlim(0, 115)
ax.axvline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
ax.text(50.5, -0.6, "50% threshold", fontsize=8, color="gray")
plt.tight_layout()
fig.savefig(FIG_DIR / "vocab_coverage_by_organism.png", dpi=150)
plt.close()
print(f"\nsaved -> {FIG_DIR / 'vocab_coverage_by_organism.png'}")


n_pre = init_report["n_pretrained_init"]
n_rand = init_report["n_random_init"]
n_tot = init_report["n_stjepa_vocab"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].pie(
    [n_pre, n_rand],
    labels=[f"pretrained\n({n_pre:,})", f"random-init\n({n_rand:,})"],
    colors=["#4C72B0", "#DD8452"],
    autopct="%1.2f%%",
    startangle=90,
    wedgeprops={"edgecolor": "white", "linewidth": 1.5},
)
axes[0].set_title(f"genejepa -> stJEPA E_id init\n(vocab size = {n_tot:,})", fontsize=10)

norm_mean = init_report["pretrained_norm_mean"]
norm_std = init_report["pretrained_norm_std"]
axes[1].bar(
    ["pretrained rows\n(L2 norm)"], [norm_mean], yerr=[norm_std],
    color="#4C72B0", capsize=6, width=0.4, edgecolor="white",
)
axes[1].set_ylabel("L2 norm", fontsize=11)
axes[1].set_title(f"E_id row L2 norms\nmean={norm_mean:.3f} +/- {norm_std:.3f}", fontsize=10)
axes[1].set_ylim(0, norm_mean * 1.5)

plt.tight_layout()
fig.savefig(FIG_DIR / "genejepa_init_coverage.png", dpi=150)
plt.close()
print(f"saved -> {FIG_DIR / 'genejepa_init_coverage.png'}")


strat_stats = manifest.groupby(["organism", "mapping_strategy"]).agg(
    n_files=("filepath_rel", "count"),
    mean_coverage=("embedding_coverage", "mean"),
).reset_index()

organisms = strat_stats["organism"].unique()
strategies = strat_stats["mapping_strategy"].unique()
strat_colors = {
    "ensembl_col_direct":      "#4C72B0",
    "ensembl_col_mouse2human": "#55A868",
    "symbol_mouse2human":      "#DD8452",
    "symbol_fly2human":        "#C44E52",
    "unmapped":                "#8172B2",
}

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(organisms))
width = 0.15
offsets = np.linspace(-len(strategies) * width / 2, len(strategies) * width / 2, len(strategies))

for offset, strat in zip(offsets, strategies):
    vals = []
    for org in organisms:
        sub = strat_stats[(strat_stats["organism"] == org) & (strat_stats["mapping_strategy"] == strat)]
        vals.append(sub["mean_coverage"].values[0] * 100 if not sub.empty else 0)
    ax.bar(x + offset, vals, width=width * 0.9,
           label=strat, color=strat_colors.get(strat, "gray"), edgecolor="white")

ax.set_xticks(x)
ax.set_xticklabels(organisms, fontsize=10)
ax.set_ylabel("mean embedding coverage (%)", fontsize=11)
ax.set_title("homolog mapping retention by species and strategy", fontsize=11)
ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_ylim(0, 110)
ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
plt.tight_layout()
fig.savefig(FIG_DIR / "homolog_retention_by_species.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"saved -> {FIG_DIR / 'homolog_retention_by_species.png'}")

print("\ndone.")
