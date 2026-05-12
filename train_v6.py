"""stJEPA v6 training entry point."""

import argparse
from pathlib import Path

import torch
import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint

from dataloader_v5 import NestedPatchDataset, collate_fn
from model_v6 import stJEPAModel


OUT_DIR   = Path("/users/aiyer51/data_rsingh47/aiyer51/stJEPA")
SHARD_DIR = OUT_DIR / "shards"
CKPT_DIR  = OUT_DIR / "checkpoints_v6"
E_ID_PATH = OUT_DIR / "genejepa_init_E_id.pt"
PERC_PATH = OUT_DIR / "genejepa_perceiver_init.pt"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch_size",         type=int,   default=16)
    p.add_argument("--gpus",               type=int,   default=1)
    p.add_argument("--max_steps",          type=int,   default=200_000)
    p.add_argument("--lr",                 type=float, default=1e-4)
    p.add_argument("--weight_decay",       type=float, default=0.05)
    p.add_argument("--warmup_steps",       type=int,   default=1_000)
    p.add_argument("--num_workers",        type=int,   default=0)
    p.add_argument("--ctx_radius",         type=float, default=300.0)
    p.add_argument("--tgt_radius",         type=float, default=150.0)
    p.add_argument("--max_genes",          type=int,   default=256)
    p.add_argument("--min_cells",          type=int,   default=16)
    p.add_argument("--ctx_max_cells",      type=int,   default=256)
    p.add_argument("--tgt_max_cells",      type=int,   default=128)
    p.add_argument("--preserve_coeff",     type=float, default=1.0)
    p.add_argument("--n_spatial_layers",   type=int,   default=3)
    p.add_argument("--val_split",          type=str,   default="val_indistribution")
    p.add_argument("--ckpt",               type=str,   default=None)
    p.add_argument("--accumulate_grad",    type=int,   default=2)
    p.add_argument("--cell_encode_chunk",  type=int,   default=64)
    p.add_argument("--skip_genejepa_init", action="store_true")
    return p.parse_args()


def build_dataloaders(args):
    common = dict(
        shard_dir     = SHARD_DIR,
        ctx_radius    = args.ctx_radius,
        tgt_radius    = args.tgt_radius,
        max_genes     = args.max_genes,
        min_cells     = args.min_cells,
        ctx_max_cells = args.ctx_max_cells,
        tgt_max_cells = args.tgt_max_cells,
    )
    train_ds = NestedPatchDataset(split="train",        shuffle_shards=True,  **common)
    val_ds   = NestedPatchDataset(split=args.val_split, shuffle_shards=False, **common)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, num_workers=args.num_workers,
        collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, num_workers=args.num_workers // 2,
        collate_fn=collate_fn, pin_memory=True,
    )
    return train_loader, val_loader


def main():
    args = parse_args()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")

    if args.ckpt is not None:
        print(f"resuming from {args.ckpt}")
        model = stJEPAModel.load_from_checkpoint(
            args.ckpt,
            preserve_coeff    = args.preserve_coeff,
            lr                = args.lr,
            weight_decay      = args.weight_decay,
            warmup_steps      = args.warmup_steps,
            cell_encode_chunk = args.cell_encode_chunk,
        )
    else:
        model = stJEPAModel(
            lr                = args.lr,
            weight_decay      = args.weight_decay,
            warmup_steps      = args.warmup_steps,
            preserve_coeff    = args.preserve_coeff,
            n_spatial_layers  = args.n_spatial_layers,
            cell_encode_chunk = args.cell_encode_chunk,
        )
        if not args.skip_genejepa_init:
            model.load_genejepa_init(str(E_ID_PATH), str(PERC_PATH))

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"trainable params: {trainable/1e6:.1f}M  |  frozen: {frozen/1e6:.1f}M")

    train_loader, val_loader = build_dataloaders(args)

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath             = CKPT_DIR,
            filename            = "stjepa-v6-{step:07d}",
            every_n_train_steps = 1_000,
            save_top_k          = -1,
            save_last           = True,
        ),
    ]

    trainer = L.Trainer(
        accelerator             = "gpu",
        devices                 = args.gpus,
        strategy                = "auto",
        precision               = "bf16-mixed",
        max_steps               = args.max_steps,
        accumulate_grad_batches = args.accumulate_grad,
        gradient_clip_val       = 1.0,
        callbacks               = callbacks,
        logger                  = True,
        log_every_n_steps       = 10,
        val_check_interval      = 5_000,
        limit_val_batches       = 50,
        enable_progress_bar     = True,
        default_root_dir        = str(OUT_DIR),
    )

    print("[train_v6] calling trainer.fit", flush=True)
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader,
                ckpt_path=args.ckpt)
    print("[train_v6] done", flush=True)


if __name__ == "__main__":
    main()
