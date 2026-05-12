"""stJEPA v5: frozen GeneJEPA backbone + single spatial-knn layer + expression preservation."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as pl


GENE_VOCAB_SIZE    = 50_685
D_MODEL            = 768
D_ID               = 384
N_LATENTS          = 128
N_ENCODER_BLOCKS   = 8
N_HEADS            = 12
N_PREDICTOR_LAYERS = 4
PREDICTOR_FFN_DIM  = 192
KNN_K              = 16
SPATIAL_FOURIER_N  = 8
EMA_START          = 0.992
EMA_END            = 0.9995
EMA_WARMUP         = 2_000
CELL_ENCODE_CHUNK  = 64


class GeneTokenizer(nn.Module):
    def __init__(
        self,
        vocab_size: int = GENE_VOCAB_SIZE,
        d: int          = D_MODEL,
        d_id: int       = D_ID,
        n_fourier: int  = 64,
        f_min: float    = 0.1,
        f_max: float    = 100.0,
    ):
        super().__init__()
        d_val = d - d_id
        freqs = torch.logspace(math.log10(f_min), math.log10(f_max), n_fourier)
        self.register_buffer("fourier_freqs", freqs.view(1, -1), persistent=False)
        self.identity_embed = nn.Embedding(vocab_size, d_id)
        self.value_encoder = nn.Sequential(
            nn.Linear(n_fourier * 2, d_val * 2),
            nn.GELU(),
            nn.Linear(d_val * 2, d_val),
        )
        self.final_proj = nn.Sequential(
            nn.LayerNorm(d_id + d_val),
            nn.Linear(d_id + d_val, d),
            nn.GELU(),
            nn.LayerNorm(d),
        )

    def forward(self, gene_indices: torch.Tensor, expr_values: torch.Tensor) -> torch.Tensor:
        id_emb = self.identity_embed(gene_indices)
        args = expr_values.unsqueeze(-1) * self.fourier_freqs
        fourier = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        val_emb = self.value_encoder(fourier)
        return self.final_proj(torch.cat([id_emb, val_emb], dim=-1))


class _LatentBlock(nn.Module):
    def __init__(self, d: int = D_MODEL, n_heads: int = N_HEADS):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d), nn.Dropout(0.1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(*[self.norm1(x)] * 3, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x


class PerceiverCellEncoder(nn.Module):
    def __init__(
        self,
        d: int         = D_MODEL,
        n_latents: int = N_LATENTS,
        n_blocks: int  = N_ENCODER_BLOCKS,
        n_heads: int   = N_HEADS,
    ):
        super().__init__()
        self._h = n_heads
        self._dh = d // n_heads
        self.latents = nn.Parameter(torch.randn(n_latents, d) * 0.02)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, d * 2, bias=False)
        self.cross_attn_norm_q = nn.LayerNorm(d)
        self.cross_attn_norm_kv = nn.LayerNorm(d)
        self.cross_attn_out_proj = nn.Linear(d, d)
        self.latent_blocks_seq = nn.Sequential(*[_LatentBlock(d, n_heads) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(d)

    def _cross_attn_fwd(self, lat, tokens, key_mask):
        M, G, d = tokens.shape
        h, dh = self._h, self._dh
        L = lat.shape[1]
        q = self.q_proj(self.cross_attn_norm_q(lat))
        k, v = self.kv_proj(self.cross_attn_norm_kv(tokens)).chunk(2, dim=-1)
        q_ = q.view(M, L, h, dh).transpose(1, 2)
        k_ = k.view(M, G, h, dh).transpose(1, 2)
        v_ = v.view(M, G, h, dh).transpose(1, 2)
        out_ = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=key_mask[:, None, None, :])
        out = out_.transpose(1, 2).reshape(M, L, d)
        return lat + self.cross_attn_out_proj(out)

    def forward(self, tokens: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        M = tokens.shape[0]
        lat = self.latents.unsqueeze(0).expand(M, -1, -1)
        lat = self._cross_attn_fwd(lat, tokens, key_mask)
        lat = self.latent_blocks_seq(lat)
        return self.final_norm(lat).mean(dim=1)


class SpatialKNNAttention(nn.Module):
    def __init__(self, d: int = D_MODEL, n_heads: int = N_HEADS, k: int = KNN_K):
        super().__init__()
        self.k = k
        self.n_heads = n_heads
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=0.1, batch_first=True)
        self.b_spatial = nn.Parameter(torch.zeros(1))

    def _neighbor_bias(self, coords, cell_mask):
        B, N, _ = coords.shape
        H = self.n_heads
        dist = (coords.unsqueeze(2) - coords.unsqueeze(1)).pow(2).sum(-1)
        big = torch.finfo(dist.dtype).max
        pad = ~cell_mask
        dist = dist.masked_fill(pad.unsqueeze(1), big).masked_fill(pad.unsqueeze(2), big)
        k_eff = min(self.k + 1, N)
        _, nn_i = dist.topk(k_eff, dim=-1, largest=False)
        nn_i = nn_i[:, :, 1:]
        nbr = torch.zeros(B, N, N, dtype=torch.bool, device=coords.device)
        nbr.scatter_(2, nn_i, True)
        bias = nbr.float() * self.b_spatial
        bias.masked_fill_(pad.unsqueeze(1).expand_as(bias), float("-inf"))
        bias.masked_fill_(pad.unsqueeze(2).expand_as(bias), float("-inf"))
        return bias.unsqueeze(1).expand(B, H, N, N).reshape(B * H, N, N)

    def forward(self, x, coords, cell_mask):
        attn_bias = self._neighbor_bias(coords, cell_mask)
        x_norm = self.norm(x)
        out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_bias, need_weights=False)
        return x + out


class SpatialFourierEncoder(nn.Module):
    def __init__(self, d: int = D_MODEL, n_freqs: int = SPATIAL_FOURIER_N):
        super().__init__()
        freqs = torch.logspace(0.0, 3.0, n_freqs)
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(n_freqs * 4, d)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x, y = coords[..., 0:1], coords[..., 1:2]
        f = self.freqs.view(1, 1, -1) * math.pi
        xf = torch.cat([torch.sin(x * f), torch.cos(x * f)], dim=-1)
        yf = torch.cat([torch.sin(y * f), torch.cos(y * f)], dim=-1)
        return self.proj(torch.cat([xf, yf], dim=-1))


class _PredictorLayer(nn.Module):
    def __init__(self, d: int = D_MODEL, n_heads: int = N_HEADS, ffn_dim: int = PREDICTOR_FFN_DIM):
        super().__init__()
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, d))

    def forward(self, tgt, ctx, ctx_key_pad):
        q = self.norm_q(tgt)
        kv = self.norm_kv(ctx)
        out, _ = self.cross(q, kv, kv, key_padding_mask=ctx_key_pad, need_weights=False)
        tgt = tgt + out
        tgt = tgt + self.ffn(self.norm_ff(tgt))
        return tgt


class SpatialPredictor(nn.Module):
    def __init__(
        self,
        d: int        = D_MODEL,
        n_layers: int = N_PREDICTOR_LAYERS,
        n_heads: int  = N_HEADS,
        ffn_dim: int  = PREDICTOR_FFN_DIM,
    ):
        super().__init__()
        self.pos_enc = SpatialFourierEncoder(d)
        self.layers = nn.ModuleList([_PredictorLayer(d, n_heads, ffn_dim) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d)

    def forward(self, ctx_emb, ctx_coords_norm, tgt_coords_norm, ctx_cell_mask):
        ctx = ctx_emb + self.pos_enc(ctx_coords_norm)
        tgt = self.pos_enc(tgt_coords_norm)
        ctx_key_pad = ~ctx_cell_mask
        for layer in self.layers:
            tgt = layer(tgt, ctx, ctx_key_pad)
        return self.out_norm(tgt)


class stJEPAModel(pl.LightningModule):
    def __init__(
        self,
        vocab_size: int         = GENE_VOCAB_SIZE,
        d: int                  = D_MODEL,
        n_latents: int          = N_LATENTS,
        n_encoder_blocks: int   = N_ENCODER_BLOCKS,
        n_heads: int            = N_HEADS,
        knn_k: int              = KNN_K,
        n_predictor_layers: int = N_PREDICTOR_LAYERS,
        predictor_ffn_dim: int  = PREDICTOR_FFN_DIM,
        lr: float               = 1e-4,
        weight_decay: float     = 0.05,
        warmup_steps: int       = 1_000,
        ema_start: float        = EMA_START,
        ema_end: float          = EMA_END,
        ema_warmup: int         = EMA_WARMUP,
        sim_coeff: float        = 1.0,
        var_coeff: float        = 25.0,
        cov_coeff: float        = 1.0,
        preserve_coeff: float   = 0.5,
        cell_encode_chunk: int  = CELL_ENCODE_CHUNK,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.tokenizer = GeneTokenizer(vocab_size, d)
        self.encoder = PerceiverCellEncoder(d, n_latents, n_encoder_blocks, n_heads)
        for p in (*self.tokenizer.parameters(), *self.encoder.parameters()):
            p.requires_grad_(False)

        self.spatial_attn = SpatialKNNAttention(d, n_heads, knn_k)
        self.predictor = SpatialPredictor(d, n_predictor_layers, n_heads, predictor_ffn_dim)

        self.t_spatial_attn = SpatialKNNAttention(d, n_heads, knn_k)
        for p in self.t_spatial_attn.parameters():
            p.requires_grad_(False)
        self._copy_student_to_teacher()

    def load_genejepa_init(self, e_id_path: str, perceiver_path: str) -> None:
        e_id = torch.load(e_id_path, map_location="cpu")
        assert e_id.shape == (GENE_VOCAB_SIZE, D_ID)
        self.tokenizer.identity_embed.weight.data.copy_(e_id)

        sd = torch.load(perceiver_path, map_location="cpu")

        tok_sd = {k.removeprefix("tokenizer."): v
                  for k, v in sd.items() if k.startswith("tokenizer.")}
        tok_sd.pop("identity_embed.weight", None)
        miss = self.tokenizer.load_state_dict(tok_sd, strict=False)
        print(f"tokenizer init  missing={miss.missing_keys}  unexpected={miss.unexpected_keys}")

        perc_sd = {k: v for k, v in sd.items() if not k.startswith("tokenizer.")}
        if "latents" in perc_sd:
            src_n = perc_sd["latents"].shape[0]
            dst_n = self.encoder.latents.shape[0]
            if src_n != dst_n:
                perc_sd["latents"] = perc_sd["latents"][:dst_n]
                print(f"latents truncated: {src_n} -> {dst_n}")
        miss = self.encoder.load_state_dict(perc_sd, strict=False)
        print(f"encoder init    missing={miss.missing_keys[:4]}  unexpected={miss.unexpected_keys[:2]}")

        for p in (*self.tokenizer.parameters(), *self.encoder.parameters()):
            p.requires_grad_(False)

        print("genejepa init loaded and frozen.")

    def _copy_student_to_teacher(self) -> None:
        for ps, pt in zip(self.spatial_attn.parameters(), self.t_spatial_attn.parameters()):
            pt.data.copy_(ps.data)

    def _ema_tau(self) -> float:
        hp = self.hparams
        t = self.global_step
        if t >= hp.ema_warmup:
            return hp.ema_end
        return hp.ema_end - (hp.ema_end - hp.ema_start) * (
            math.cos(math.pi * t / hp.ema_warmup) + 1
        ) / 2

    @torch.no_grad()
    def _update_teacher(self) -> None:
        tau = self._ema_tau()
        for ps, pt in zip(self.spatial_attn.parameters(), self.t_spatial_attn.parameters()):
            pt.data.mul_(tau).add_(ps.data, alpha=1 - tau)

    @staticmethod
    def _normalize_coords(ctx_coords, ctx_mask, tgt_coords, tgt_mask):
        big = 1e9
        all_coords = torch.cat([ctx_coords, tgt_coords], dim=1)
        all_mask = torch.cat([ctx_mask, tgt_mask], dim=1)
        c = all_coords.clone()
        c[~all_mask] = big
        xy_min = c.min(dim=1, keepdim=True).values
        c[~all_mask] = -big
        xy_max = c.max(dim=1, keepdim=True).values
        extent = (xy_max - xy_min).amax(dim=-1, keepdim=True).clamp(min=1.0)

        def _norm(coords, mask):
            n = (coords - xy_min) / extent
            n[~mask] = 0.0
            return n

        return _norm(ctx_coords, ctx_mask), _norm(tgt_coords, tgt_mask)

    def _encode_cells(self, gene_indices, expr_values, key_mask, cell_mask, tokenizer, encoder):
        B, N, G = gene_indices.shape
        d = self.hparams.d
        chunk = self.hparams.cell_encode_chunk

        gi_flat = gene_indices.view(B * N, G)
        ev_flat = expr_values.view(B * N, G)
        km_flat = key_mask.view(B * N, G)
        cm_flat = cell_mask.view(B * N)
        real = cm_flat.nonzero(as_tuple=False).squeeze(-1)

        if real.numel() == 0:
            return gene_indices.new_zeros(B * N, d, dtype=torch.get_default_dtype()).view(B, N, d)

        emb_chunks = []
        for i in range(0, real.numel(), chunk):
            idx = real[i: i + chunk]
            tokens = tokenizer(gi_flat[idx], ev_flat[idx])
            emb_chunks.append(encoder(tokens, km_flat[idx]))

        all_emb = torch.cat(emb_chunks, dim=0)
        out = gene_indices.new_zeros(B * N, d, dtype=torch.get_default_dtype())
        out[real] = all_emb.to(out.dtype)
        return out.view(B, N, d)

    @staticmethod
    def _cosine_loss(pred, target, mask):
        p = pred[mask].float()
        t = target[mask].float().detach()
        return (1.0 - F.cosine_similarity(p, t, dim=-1, eps=1e-8)).mean()

    @staticmethod
    def _vicreg(z, mask):
        flat = z[mask].float()
        if flat.shape[0] < 2:
            zero = z.new_zeros(())
            return zero, zero
        mu = flat.mean(0, keepdim=True)
        flat_c = flat - mu
        var = flat_c.pow(2).mean(0)
        L_var = F.relu(1.0 - (var + 1e-4).sqrt()).mean()
        n = flat.shape[0]
        cov = (flat_c.T @ flat_c) / (n - 1)
        d = flat.shape[1]
        L_cov = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / d
        return L_var, L_cov

    def training_step(self, batch, batch_idx):
        ctx = batch["context"]
        tgt = batch["target"]
        hp = self.hparams

        ctx_cn, tgt_cn = self._normalize_coords(
            ctx["coords"], ctx["cell_mask"], tgt["coords"], tgt["cell_mask"]
        )

        with torch.no_grad():
            ctx_emb = self._encode_cells(
                ctx["gene_indices"], ctx["expr_values"], ctx["key_mask"], ctx["cell_mask"],
                self.tokenizer, self.encoder,
            )
            tgt_emb = self._encode_cells(
                tgt["gene_indices"], tgt["expr_values"], tgt["key_mask"], tgt["cell_mask"],
                self.tokenizer, self.encoder,
            )

        ctx_spatial = self.spatial_attn(ctx_emb, ctx["coords"], ctx["cell_mask"])
        z_hat = self.predictor(ctx_spatial, ctx_cn, tgt_cn, ctx["cell_mask"])

        with torch.no_grad():
            z_tgt = self.t_spatial_attn(tgt_emb, tgt["coords"], tgt["cell_mask"])

        L_sim = self._cosine_loss(z_hat, z_tgt, tgt["cell_mask"])
        L_var, L_cov = self._vicreg(z_hat, tgt["cell_mask"])
        v_ctx, c_ctx = self._vicreg(ctx_spatial, ctx["cell_mask"])

        L_preserve = (1.0 - F.cosine_similarity(
            ctx_spatial[ctx["cell_mask"]].float(),
            ctx_emb[ctx["cell_mask"]].float(),
            dim=-1, eps=1e-8,
        )).mean()

        loss = (hp.sim_coeff      * L_sim
                + hp.var_coeff    * L_var
                + hp.cov_coeff    * L_cov
                + 20.0            * v_ctx
                + 1.0             * c_ctx
                + hp.preserve_coeff * L_preserve)

        self.log_dict({
            "train/loss":       loss,    "train/L_sim":      L_sim,
            "train/L_var":      L_var,   "train/L_cov":      L_cov,
            "train/var_ctx":    v_ctx,   "train/cov_ctx":    c_ctx,
            "train/L_preserve": L_preserve,
            "train/tau":        self._ema_tau(),
        }, on_step=True, prog_bar=True)

        print(
            f"[step={self.global_step}  loss={loss.item():.4f}"
            f"  L_sim={L_sim.item():.4f}  L_var={L_var.item():.4f}"
            f"  L_preserve={L_preserve.item():.4f}]",
            flush=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        print(f"[model_v5] validation_step  batch_idx={batch_idx}", flush=True)
        ctx = batch["context"]
        tgt = batch["target"]
        hp = self.hparams

        ctx_cn, tgt_cn = self._normalize_coords(
            ctx["coords"], ctx["cell_mask"], tgt["coords"], tgt["cell_mask"]
        )
        with torch.no_grad():
            ctx_emb = self._encode_cells(
                ctx["gene_indices"], ctx["expr_values"], ctx["key_mask"], ctx["cell_mask"],
                self.tokenizer, self.encoder,
            )
            tgt_emb = self._encode_cells(
                tgt["gene_indices"], tgt["expr_values"], tgt["key_mask"], tgt["cell_mask"],
                self.tokenizer, self.encoder,
            )

        ctx_spatial = self.spatial_attn(ctx_emb, ctx["coords"], ctx["cell_mask"])
        z_hat = self.predictor(ctx_spatial, ctx_cn, tgt_cn, ctx["cell_mask"])

        with torch.no_grad():
            z_tgt = self.t_spatial_attn(tgt_emb, tgt["coords"], tgt["cell_mask"])

        L_sim = self._cosine_loss(z_hat, z_tgt, tgt["cell_mask"])
        L_var, L_cov = self._vicreg(z_hat, tgt["cell_mask"])
        v_ctx, c_ctx = self._vicreg(ctx_spatial, ctx["cell_mask"])

        L_preserve = (1.0 - F.cosine_similarity(
            ctx_spatial[ctx["cell_mask"]].float(),
            ctx_emb[ctx["cell_mask"]].float(),
            dim=-1, eps=1e-8,
        )).mean()

        loss = (hp.sim_coeff      * L_sim
                + hp.var_coeff    * L_var
                + hp.cov_coeff    * L_cov
                + 20.0            * v_ctx
                + 1.0             * c_ctx
                + hp.preserve_coeff * L_preserve)

        self.log_dict({
            "val/loss":       loss,  "val/L_sim":       L_sim,
            "val/L_var":      L_var, "val/L_cov":       L_cov,
            "val/L_preserve": L_preserve,
        }, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def on_after_backward(self) -> None:
        self._update_teacher()

    def configure_optimizers(self):
        hp = self.hparams
        params = list(self.spatial_attn.parameters()) + list(self.predictor.parameters())
        opt = torch.optim.AdamW(params, lr=hp.lr, weight_decay=hp.weight_decay, betas=(0.9, 0.98))
        warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=hp.warmup_steps)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100_000)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], milestones=[hp.warmup_steps])
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    @torch.no_grad()
    def embed_cells(
        self,
        gene_indices: torch.Tensor,
        expr_values:  torch.Tensor,
        key_mask:     torch.Tensor,
        cell_mask:    torch.Tensor,
        coords:       torch.Tensor,
        use_teacher:  bool = True,
    ) -> torch.Tensor:
        spa = self.t_spatial_attn if use_teacher else self.spatial_attn
        emb = self._encode_cells(gene_indices, expr_values, key_mask, cell_mask,
                                 self.tokenizer, self.encoder)
        return spa(emb, coords, cell_mask)
