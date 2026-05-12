# stJEPA

Joint-embedding predictive architecture for spatial transcriptomics. Frozen GeneJEPA backbone with a trainable spatial KNN-attention stack and a small predictor.

## Layout

Preprocessing (phases 1-9 from the corpus characterization plan):

| File | Phase |
|---|---|
| `phase2_genejepa_init.py` | 2.6/2.7 -- build E_id from GeneJEPA, export Perceiver state dict |
| `phase2_figures.py` | 2 -- vocab and homolog coverage figures |
| `phase3_coordinate_semantics.py` | 3 -- coord units and to_microns_factor per file |
| `phase4_section_detection.py` | 4 -- DBSCAN-based section detection |
| `phase4_stereo_rerun.py` | 4 -- rerun on stereo-seq files with patched factors |
| `phase5_knn_feasibility.py` | 5 -- density, k choice, max edge length |
| `phase6_expression_qc.py` | 6 -- normalization state classification + qc |
| `normalization_pipeline.py` | 6/9 -- normalize_to_lognorm + zscore_stats utilities |
| `phase7_spatial_validation.py` | 7 -- per-section Moran's I on PCs |
| `phase8_splits.py` | 8 -- train / val / held-out splits |
| `phase9_fix_gene_map.py` | 9 -- dense per-file gene_index_map |
| `preprocess.py` | 9 -- shard writer |
| `phase9_smoke_test.py` | 9 -- end-to-end smoke test on one section per norm state |
| `dataloader.py` | 9 -- ShardedSectionDataset (independent context/target) |
| `dataloader_v5.py` | 9 -- NestedPatchDataset (target inside context) |

Models and training:

| File | Notes |
|---|---|
| `model_v5.py` | single spatial-knn layer, expression preservation loss |
| `train_v5.py` | v5 training entry point |
| `model_v6.py` | 3 stacked spatial-knn layers, lower preserve_coeff |
| `train_v6.py` | v6 training entry point |

## Usage

Phases are run in order, each producing artifacts the next phase reads. Training scripts expect the artifacts of phase 2 (`genejepa_init_E_id.pt`, `genejepa_perceiver_init.pt`) and phase 9 (`shards/`).

```
python train_v5.py
python train_v6.py
```

`--ckpt` resumes from a saved checkpoint.
