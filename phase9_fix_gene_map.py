"""rebuild gene_index_map.parquet with dense per-file int32 arrays (gene_indices[local_pos] = vocab_idx or -1)."""

import pickle
import traceback
from pathlib import Path

import anndata
import numpy as np
import pandas as pd


STJEPA_ROOT   = Path("/users/aiyer51/data_rsingh47/ajain181/stJEPA")
ARTIFACTS     = STJEPA_ROOT / "artifacts"
PREPROCESSING = STJEPA_ROOT / "preprocessing"
OUT_DIR       = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")

VOCAB_PATH = ARTIFACTS / "gene_vocabulary.parquet"


print("loading gene vocabulary ...")
vocab = pd.read_parquet(VOCAB_PATH)
ensg_to_idx: dict[str, int] = dict(zip(vocab["ensembl_id"], vocab["gene_idx"]))
print(f"  vocab size: {len(ensg_to_idx)}")

print("loading homolog maps ...")
mouse_sym2ensg = pickle.load(open(PREPROCESSING / "mouse_symbol2humanensg.pkl", "rb"))
mouseid2humanid = pickle.load(open(PREPROCESSING / "mouseid2humanid.pkl", "rb"))
fly_sym2ensg = pickle.load(open(PREPROCESSING / "fly_symbol2humanensg.pkl", "rb"))

print("loading manifest ...")
manifest = pd.read_parquet(OUT_DIR / "corpus_manifest.parquet")
print(f"  {len(manifest)} files\n")


def resolve_gene_ids(adata, row) -> list[str]:
    org = str(row["organism"]) if pd.notna(row["organism"]) else "unknown"
    ecol = str(row["ensembl_col"]) if pd.notna(row["ensembl_col"]) else None
    var = adata.var

    ids = None
    if ecol == "index":
        ids = var.index.astype(str).tolist()
    elif ecol and ecol in var.columns:
        ids = var[ecol].astype(str).tolist()

    if ids is not None:
        ids = [g.split(".")[0] if "." in g else g for g in ids]
        if ids and ids[0].startswith("ENSMUSG"):
            ids = [mouseid2humanid.get(g, g) for g in ids]
        return ids

    sym_col = next(
        (c for c in ("feature_name", "gene_name", "gene_symbols", "gene_symbol")
         if c in var.columns),
        None,
    )
    syms = var[sym_col].astype(str).tolist() if sym_col else var.index.astype(str).tolist()

    if org == "mouse":
        return [mouse_sym2ensg.get(s, "") for s in syms]
    if org == "drosophila":
        return [fly_sym2ensg.get(s, "") for s in syms]
    return [""] * len(syms)


gene_index_rows = []
errors = []

for i, row in manifest.iterrows():
    frel  = row["filepath_rel"]
    fpath = row["filepath_abs"]

    try:
        adata = anndata.read_h5ad(fpath, backed="r")
        n_vars = adata.n_vars
        gene_ids = resolve_gene_ids(adata, row)
        adata.file.close()

        dense = np.full(n_vars, -1, dtype=np.int32)
        for local_pos, eid in enumerate(gene_ids):
            if eid in ensg_to_idx:
                dense[local_pos] = ensg_to_idx[eid]

        gene_index_rows.append({"filepath_rel": frel, "gene_indices": dense})

        n_mapped = int((dense >= 0).sum())
        if (i + 1) % 100 == 0 or n_mapped == 0:
            print(f"  [{i+1}/{len(manifest)}] {frel}  mapped={n_mapped}/{n_vars}", flush=True)

    except Exception as e:
        tb = traceback.format_exc()
        errors.append(f"{frel}: {e}\n{tb}")
        gene_index_rows.append({"filepath_rel": frel, "gene_indices": np.array([], dtype=np.int32)})
        print(f"  error [{i+1}]: {frel} -- {e}", flush=True)

print(f"\ndone. {len(gene_index_rows)} rows, {len(errors)} errors.", flush=True)

out_path = OUT_DIR / "gene_index_map.parquet"
pd.DataFrame(gene_index_rows).to_parquet(out_path, index=False)
print(f"saved -> {out_path}")

if errors:
    log_path = OUT_DIR / "gene_map_rebuild_log.txt"
    with open(log_path, "w") as f:
        f.write("\n\n".join(errors))
    print(f"errors logged -> {log_path}")

print("done.")
