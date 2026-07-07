"""
The Sleep-AM architecture and its training objectives.

Mirrors the paper's Fig. 1: per-hub 1D-ResNet encoders (A/B) produce a unified
token grid, a weight-shared Perceiver-style latent buffer performs N
cross-attention + self-attention passes over it (C), and four task heads read
off the pooled latent state (D). `multitask_loss` implements Eq. 5 (the
label-availability-masked sum of AHI/age/event/Cox terms) and `msm_loss`
implements the data2vec-style masked-signal-modeling pretraining loss (Eq. 6).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config, HUB_NAMES, N_HUBS, N_DISEASES, N_EVENT_CLASSES

class ResBlock1d(nn.Module):
    def __init__(self, c, k=7, p=0.1):
        super().__init__()
        pad = k // 2
        self.net = nn.Sequential(
            nn.Conv1d(c, c, k, padding=pad), nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(p),
            nn.Conv1d(c, c, k, padding=pad), nn.BatchNorm1d(c))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class HubEncoder(nn.Module):
    def __init__(self, c_in, d, blocks=2, p=0.1):
        super().__init__()
        hidden = max(16, d // 2)
        self.stem = nn.Sequential(nn.Conv1d(c_in, hidden, 7, 2, 3),
                                  nn.BatchNorm1d(hidden), nn.GELU())
        self.blocks = nn.Sequential(*[ResBlock1d(hidden, p=p) for _ in range(blocks)])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(hidden, d)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.proj(self.pool(x).squeeze(-1))


class InteractionBlock(nn.Module):
    def __init__(self, d, heads, ffn_mult=2, p=0.1):
        super().__init__()
        self.cross = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, d * ffn_mult), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(d * ffn_mult, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, latents, tokens, key_padding_mask=None):
        a, _ = self.cross(self.n1(latents), tokens, tokens, key_padding_mask=key_padding_mask)
        latents = latents + a
        h = self.n2(latents)
        a, _ = self.self_attn(h, h, h)
        latents = latents + a
        return latents + self.ffn(self.n3(latents))


class CrossDecoder(nn.Module):
    def __init__(self, d, heads, ffn_mult=2, p=0.1):
        super().__init__()
        self.cross = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, d * ffn_mult), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(d * ffn_mult, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, query, latents):
        a, _ = self.cross(self.n1(query), latents, latents)
        query = query + a
        return query + self.ffn(self.n2(query))


class SleepAM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, T, L = cfg.embed_dim, cfg.tokens_per_window, cfg.n_latents
        self.encoders = nn.ModuleDict({
            h: HubEncoder(cfg.hub_specs[h]["channels"], d, cfg.res_blocks, cfg.dropout)
            for h in HUB_NAMES})
        self.hub_emb = nn.Parameter(torch.randn(N_HUBS, d) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(T, d) * 0.02)
        self.missing_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.mask_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.latent_buffer = nn.Parameter(torch.randn(L, d) * 0.02)
        if cfg.share_pass_weights:
            self.block = InteractionBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout)
            self.blocks = None
        else:
            self.blocks = nn.ModuleList([InteractionBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout)
                                         for _ in range(cfg.n_passes)])
            self.block = None
        self.temporal_q = nn.Parameter(torch.randn(T, d) * 0.02)
        if getattr(cfg, "token_transformer", False):
            _tl = nn.TransformerEncoderLayer(d, cfg.n_heads, dim_feedforward=cfg.ffn_mult * d,
                                             batch_first=True, dropout=cfg.dropout, activation="gelu")
            self.token_tf = nn.TransformerEncoder(_tl, cfg.token_tf_layers)
            self.tok_pos = nn.Parameter(torch.randn(T, d) * 0.02)
        else:
            self.token_tf = None
        self.temporal_dec = CrossDecoder(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout)
        self.recon_dec = CrossDecoder(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout)
        self.recon_out = nn.Linear(d, d)
        self.ahi_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.age_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.event_head = nn.Linear(d, N_EVENT_CLASSES)
        self.disease_head = nn.Linear(d, N_DISEASES)

    def encode_hub_tokens(self, signals, presence):
        B, T, d = presence.size(0), self.cfg.tokens_per_window, self.cfg.embed_dim
        out = torch.zeros(B, N_HUBS, T, d, device=presence.device)
        for hi, hub in enumerate(HUB_NAMES):
            x = signals[hub]; C, S = x.shape[1], x.shape[3]
            x = x.permute(0, 2, 1, 3).reshape(B * T, C, S)
            out[:, hi] = self.encoders[hub](x).reshape(B, T, d)
        if self.token_tf is not None:                 # temporal self-attention within each hub
            o = out.reshape(B * N_HUBS, T, d) + self.tok_pos.view(1, T, d)
            out = self.token_tf(o).reshape(B, N_HUBS, T, d)
        return out

    def assemble_tokens(self, hub_tok, presence, mask=None):
        B, H, T, d = hub_tok.shape
        x = hub_tok.clone()
        if mask is not None:
            x[mask] = self.mask_emb
        x[presence < 0.5] = self.missing_emb
        x = x + self.hub_emb.view(1, H, 1, d) + self.pos_emb.view(1, 1, T, d)
        return x.reshape(B, H * T, d)

    def reason(self, tokens):
        B = tokens.size(0)
        latents = self.latent_buffer.unsqueeze(0).expand(B, -1, -1).contiguous()
        for p in range(self.cfg.n_passes):
            blk = self.block if self.block is not None else self.blocks[p]
            latents = blk(latents, tokens)
        return latents

    def forward(self, batch, mode="finetune", mask=None):
        presence = batch["presence"]
        hub_tok = self.encode_hub_tokens(batch["signals"], presence)
        tokens = self.assemble_tokens(hub_tok, presence, mask=mask)
        latents = self.reason(tokens)
        out = {}
        if mode == "pretrain":
            B, H, T, d = hub_tok.shape
            q = (self.hub_emb.view(1, H, 1, d) + self.pos_emb.view(1, 1, T, d))
            q = q.expand(B, H, T, d).reshape(B, H * T, d)
            out["recon"] = self.recon_out(self.recon_dec(q, latents)).reshape(B, H, T, d)
            out["recon_target"] = hub_tok.detach()
            return out
        pooled = latents.mean(1)
        out["ahi"] = self.ahi_head(pooled).squeeze(-1)
        out["age"] = self.age_head(pooled).squeeze(-1)
        out["risk"] = self.disease_head(pooled)
        tq = self.temporal_q.unsqueeze(0).expand(presence.size(0), -1, -1)
        out["event_logits"] = self.event_head(self.temporal_dec(tq, latents))
        out["latents"] = latents
        return out


# ============================================================================
# 8. LOSSES
# ============================================================================

def cox_ph_loss(risk, time, event):
    if event.sum() < 1:
        return risk.sum() * 0.0
    order = torch.argsort(time, descending=True)
    risk, event = risk[order], event[order]
    log_cum = torch.logcumsumexp(risk, dim=0)
    return -((risk - log_cum) * event).sum() / event.sum().clamp(min=1.0)


def multitask_loss(out, batch, cfg):
    logs = {}; total = out["ahi"].new_zeros(())
    m = batch["has_ahi"] > 0.5
    if m.any():
        l = F.smooth_l1_loss(out["ahi"][m], batch["ahi"][m]); total = total + cfg.w_ahi * l; logs["ahi"] = float(l)
    m = batch["has_age"] > 0.5
    if m.any():
        l = F.l1_loss(out["age"][m], batch["age"][m]); total = total + cfg.w_age * l; logs["age"] = float(l)
    m = batch["has_events"] > 0.5
    if m.any():
        l = F.cross_entropy(out["event_logits"][m].reshape(-1, N_EVENT_CLASSES),
                            batch["events"][m].reshape(-1))
        total = total + cfg.w_event * l; logs["event"] = float(l)
    m = batch["has_disease"] > 0.5
    if m.any():
        risk, st, se, sm = out["risk"][m], batch["surv_time"][m], batch["surv_event"][m], batch["surv_mask"][m]
        dl = risk.new_zeros(()); cnt = 0
        for d in range(N_DISEASES):
            dm = sm[:, d] > 0.5
            if int(dm.sum()) >= 2 and float(se[dm, d].sum()) >= 1:
                dl = dl + cox_ph_loss(risk[dm, d], st[dm, d], se[dm, d]); cnt += 1
        if cnt:
            dl = dl / cnt; total = total + cfg.w_disease * dl; logs["disease"] = float(dl)
    logs["total"] = float(total)
    return total, logs


def build_msm_mask(presence, cfg, device):
    B, T = presence.size(0), cfg.tokens_per_window
    mask = torch.rand(B, N_HUBS, T, device=device) < cfg.mask_ratio
    return mask & (presence.unsqueeze(-1) > 0.5)


def msm_loss(out, mask):
    if mask.sum() < 1:
        return out["recon"].sum() * 0.0
    return F.mse_loss(out["recon"][mask], out["recon_target"][mask])


# ============================================================================
# 9. METRICS
# ============================================================================

