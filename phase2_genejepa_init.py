"""phase 2.6/2.7: build stJEPA E_id from genejepa identity_embed + export perceiver state dict."""

import sys
import json
import math
from pathlib import Path

import pandas as pd
import torch


GENEJEPA_REPO    = Path("/users/aiyer51/data_rsingh47/aiyer51/GeneJEPA_repo")
GENEJEPA_DIR     = Path("/users/aiyer51/data_rsingh47/aiyer51/GeneJEPA")
STJEPA_ARTIFACTS = Path("/users/aiyer51/data_rsingh47/ajain181/stJEPA/artifacts")
OUT_DIR          = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")

CKPT_PATH      = GENEJEPA_DIR / "genejepa-epoch=49.ckpt"
GENE_META_PATH = GENEJEPA_DIR / "gene_metadata.parquet"
STJEPA_VOCAB   = STJEPA_ARTIFACTS / "gene_vocabulary.parquet"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# genejepa repo on path so torch.load can resolve the config dataclasses
sys.path.insert(0, str(GENEJEPA_REPO))
from genejepa.configs import ModelConfig, TrainingConfig, DataConfig, ExperimentConfig
import __main__
__main__.ModelConfig      = ModelConfig
__main__.TrainingConfig   = TrainingConfig
__main__.DataConfig       = DataConfig
__main__.ExperimentConfig = ExperimentConfig

print("loading checkpoint ...")
ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
state_dict = ckpt["state_dict"]

genejepa_E_id = state_dict["model.student_encoder.tokenizer.identity_embed.weight"]
print(f"genejepa identity_embed shape: {tuple(genejepa_E_id.shape)}")

gene_meta = pd.read_parquet(GENE_META_PATH)
token_id_min = int(gene_meta["token_id"].min())
token_id_max = int(gene_meta["token_id"].max())
print(f"genejepa vocab: {len(gene_meta)} genes, token_id range [{token_id_min}, {token_id_max}]")

genejepa_lookup: dict[str, int] = {
    row["ensembl_id"]: int(row["token_id"]) - token_id_min
    for _, row in gene_meta.iterrows()
}

stjepa_vocab = pd.read_parquet(STJEPA_VOCAB)
n_vocab = len(stjepa_vocab)
E_id_dim = genejepa_E_id.shape[1]
print(f"stJEPA vocab: {n_vocab} genes, E_id dim: {E_id_dim}")

pretrained_norms = genejepa_E_id.norm(dim=1).float()
norm_mean = pretrained_norms.mean().item()
norm_std = pretrained_norms.std().item()
print(f"pretrained row L2 norm: mean={norm_mean:.4f}  std={norm_std:.4f}")

stjepa_E_id = torch.empty(n_vocab, E_id_dim, dtype=torch.float32)

n_pretrained = 0
n_random = 0
random_init_genes: list[str] = []

for _, row in stjepa_vocab.iterrows():
    gene_idx = int(row["gene_idx"])
    ensembl_id = str(row["ensembl_id"])

    if ensembl_id in genejepa_lookup:
        src_row = genejepa_lookup[ensembl_id]
        stjepa_E_id[gene_idx] = genejepa_E_id[src_row].float()
        n_pretrained += 1
    else:
        # gaussian init scaled to match the pretrained row-norm distribution
        vec = torch.randn(E_id_dim)
        target_norm = max(norm_mean + torch.randn(1).item() * norm_std, 1e-3)
        stjepa_E_id[gene_idx] = vec * (target_norm / (vec.norm().item() + 1e-8))
        n_random += 1
        random_init_genes.append(ensembl_id)

coverage_rate = n_pretrained / n_vocab
print(f"\n-- phase 2.6 results --")
print(f"  n_pretrained_init : {n_pretrained:,}  ({coverage_rate:.1%})")
print(f"  n_random_init     : {n_random:,}  ({1-coverage_rate:.1%})")
print(f"  coverage_rate     : {coverage_rate:.4f}")

e_id_path = OUT_DIR / "genejepa_init_E_id.pt"
torch.save(stjepa_E_id, e_id_path)
print(f"\nsaved E_id -> {e_id_path}")

perceiver_sd = {
    k.removeprefix("model.student_encoder."): v
    for k, v in state_dict.items()
    if k.startswith("model.student_encoder.")
}

perceiver_path = OUT_DIR / "genejepa_perceiver_init.pt"
torch.save(perceiver_sd, perceiver_path)
print(f"saved full perceiver state dict ({len(perceiver_sd)} tensors) -> {perceiver_path}")

report = {
    "n_stjepa_vocab":           n_vocab,
    "n_genejepa_vocab":         len(gene_meta),
    "n_pretrained_init":        n_pretrained,
    "n_random_init":            n_random,
    "coverage_rate":            round(coverage_rate, 6),
    "E_id_shape":               list(stjepa_E_id.shape),
    "E_id_dim":                 E_id_dim,
    "pretrained_norm_mean":     round(norm_mean, 6),
    "pretrained_norm_std":      round(norm_std, 6),
    "genejepa_token_id_min":    token_id_min,
    "genejepa_token_id_max":    token_id_max,
    "random_init_genes_sample": random_init_genes[:20],
    "phase_2_7": {
        "perceiver_keys_count": len(perceiver_sd),
        "latents_shape": list(state_dict["model.student_encoder.latents"].shape),
    },
}

report_path = OUT_DIR / "init_coverage_report.json"
with open(report_path, "w") as f:
    json.dump(report, f, indent=2)
print(f"saved coverage report -> {report_path}")
print("\ndone.")
