"""phase 8: build train/val/held-out splits at section granularity."""

import numpy as np
import pandas as pd
from pathlib import Path


OUT_DIR = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")
np.random.seed(42)

manifest  = pd.read_parquet(OUT_DIR / "corpus_manifest.parquet")
sec_stats = pd.read_parquet(OUT_DIR / "section_stats.parquet")
norm_df   = pd.read_parquet(OUT_DIR / "normalization_states.parquet")
donor_df  = pd.read_parquet(OUT_DIR / "donor_mapping.parquet")

TRAINABLE = {"raw", "raw_in_layers", "lognormed", "lognormed_zscored"}
trainable_rels = set(norm_df[norm_df["norm_state"].isin(TRAINABLE)]["filepath_rel"])

base = sec_stats.merge(
    manifest[["filepath_rel", "platform", "organism"]], on="filepath_rel"
).query("filepath_rel in @trainable_rels").copy()
base = base.merge(
    donor_df[["filepath_rel", "section_id", "donor_id"]],
    on=["filepath_rel", "section_id"], how="left"
)

print(f"trainable sections: {len(base)}")
print(base.groupby("platform").size().rename("sections").to_string())
print()

splits: dict = {}

plat_mask = base["platform"] == "xenium_10x"
for _, r in base[plat_mask].iterrows():
    splits[(r.filepath_rel, r.section_id)] = "held_out_platform"
print(f"held_out_platform  (xenium_10x):         {plat_mask.sum():>5} sections")

remaining = base[~base.apply(lambda r: (r.filepath_rel, r.section_id) in splits, axis=1)]
org_mask = remaining["organism"].isin(["xenopus", "zebrafish"])
for _, r in remaining[org_mask].iterrows():
    splits[(r.filepath_rel, r.section_id)] = "held_out_organism"
print(f"held_out_organism  (xenopus+zebrafish):  {org_mask.sum():>5} sections")

# per-platform target ~10% of donor-mapped sections; one donor must not dominate.
MAX_DONOR_SECTIONS = 50

remaining = base[~base.apply(lambda r: (r.filepath_rel, r.section_id) in splits, axis=1)].copy()
donor_sections = remaining[remaining["donor_id"].notna()].copy()

held_donor_count = 0
for plat, grp in donor_sections.groupby("platform"):
    target = max(1, int(round(len(grp) * 0.10)))

    donor_counts = grp.groupby("donor_id").size().sort_values(ascending=False)
    eligible = donor_counts[(donor_counts >= 3) & (donor_counts <= MAX_DONOR_SECTIONS)]
    if len(eligible) == 0:
        eligible = donor_counts[donor_counts <= MAX_DONOR_SECTIONS]
    if len(eligible) == 0:
        eligible = donor_counts

    selected_donors = []
    accumulated = 0
    for donor, n in eligible.items():
        if accumulated >= target:
            break
        selected_donors.append(donor)
        accumulated += n

    held = grp[grp["donor_id"].isin(selected_donors)]
    for _, r in held.iterrows():
        splits[(r.filepath_rel, r.section_id)] = "held_out_donor"
    held_donor_count += len(held)
    print(f"  held_out_donor  {plat:25s}: {len(held):>4} sections "
          f"({len(selected_donors)} donors: {selected_donors[:3]}{'...' if len(selected_donors)>3 else ''})")

print(f"held_out_donor     (total):              {held_donor_count:>5} sections")

remaining = base[~base.apply(lambda r: (r.filepath_rel, r.section_id) in splits, axis=1)].copy()

val_rows = []
for plat, grp in remaining.groupby("platform"):
    n_val = max(1, int(round(len(grp) * 0.05)))
    val_rows.append(grp.sample(n_val, random_state=42))

val_df = pd.concat(val_rows, ignore_index=True)
for _, r in val_df.iterrows():
    splits[(r.filepath_rel, r.section_id)] = "val_indistribution"

print(f"val_indistribution (5% per platform):    {len(val_df):>5} sections")

remaining = base[~base.apply(lambda r: (r.filepath_rel, r.section_id) in splits, axis=1)]
for _, r in remaining.iterrows():
    splits[(r.filepath_rel, r.section_id)] = "train"

print(f"train:                                   {(pd.Series(list(splits.values()))=='train').sum():>5} sections")

rows = [{"filepath_rel": k[0], "section_id": k[1], "split_name": v}
        for k, v in splits.items()]
splits_df = pd.DataFrame(rows)

splits_df = splits_df.merge(
    base[["filepath_rel", "section_id", "platform", "organism", "n_cells"]],
    on=["filepath_rel", "section_id"], how="left"
)

splits_df.to_parquet(OUT_DIR / "splits.parquet", index=False)
print(f"\nsaved -> splits.parquet  ({len(splits_df)} rows)")

print("\n-- split summary --")
summary = splits_df.groupby("split_name").agg(
    n_sections=("section_id", "count"),
    n_cells=("n_cells", "sum"),
).sort_values("n_sections", ascending=False)
print(summary.to_string())

print("\n-- split x platform --")
print(splits_df.groupby(["split_name", "platform"]).size().unstack(fill_value=0).to_string())

print("\n-- split x organism --")
print(splits_df.groupby(["split_name", "organism"]).size().unstack(fill_value=0).to_string())

lines = [
    "stJEPA splits -- phase 8\n",
    "=" * 60 + "\n\n",
    "design\n",
    "  train              : pretraining corpus\n",
    "  val_indistribution : 5% random sections per platform\n",
    "  held_out_platform  : all xenium_10x sections\n",
    "  held_out_organism  : all xenopus + zebrafish sections\n",
    "  held_out_donor     : ~10% of donor-mapped sections per platform\n\n",
    "counts\n",
    summary.to_string() + "\n\n",
    "by platform\n",
    splits_df.groupby(["split_name", "platform"]).size().unstack(fill_value=0).to_string() + "\n",
]

with open(OUT_DIR / "splits_summary.txt", "w") as f:
    f.writelines(lines)
print(f"saved -> splits_summary.txt")
print("\ndone.")
