"""
Phase 3a: Tri-Task 3D-Aware Antibody-Antigen Co-Prediction Model with
Hard-Negative-Mined Pairwise Contact Loss & Antibody-Conditioned FiLM Modulation.

Predicts:
  1. Per-residue Epitope probabilities on Antigen
  2. Per-residue Paratope probabilities on Antibody Fv (VH + VL)
  3. Pairwise Residue-Residue Contact Map (L_ag x L_ab) with contact-guided
     evidence pooling into Epitope & Paratope heads.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary Focal Loss with mask support for 1D padded tensors."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        valid = mask.float()
        return (loss * valid).sum() / valid.sum().clamp(min=1.0)


class HardNegativeContactLoss(nn.Module):
    """
    Balanced 2D Pairwise Contact Map Loss using per-complex Top-K Hard-Negative Mining.
    Prevents ~60,000 non-contact background pairs from drowning out ~35 true contact pairs.
    """

    def __init__(self, neg_ratio: int = 10, min_neg: int = 128):
        super().__init__()
        self.neg_ratio = neg_ratio
        self.min_neg = min_neg

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        total_loss = logits.new_tensor(0.0, dtype=torch.float32)
        logits_f = logits.float()
        targets_f = targets.float()
        valid_batches = 0
        for b in range(logits_f.shape[0]):
            m = mask[b]
            if not m.any():
                continue
            l_b = logits_f[b][m]
            t_b = targets_f[b][m]
            pos_mask = t_b > 0.5
            neg_mask = ~pos_mask
            n_pos = int(pos_mask.sum().item())
            if n_pos == 0 or not neg_mask.any():
                continue

            pos_loss = F.binary_cross_entropy_with_logits(l_b[pos_mask], t_b[pos_mask], reduction="mean")
            neg_logits = l_b[neg_mask]
            k_hard = min(neg_logits.numel(), max(self.min_neg, n_pos * self.neg_ratio))
            hard_neg_logits = torch.topk(neg_logits, k=k_hard, largest=True).values
            neg_loss = F.binary_cross_entropy_with_logits(
                hard_neg_logits, torch.zeros_like(hard_neg_logits), reduction="mean"
            )
            total_loss = total_loss + 0.5 * (pos_loss + neg_loss)
            valid_batches += 1

        return total_loss / max(1, valid_batches)


class Spatial3DLocalBlock(nn.Module):
    """
    Aggregates features from spatially adjacent antigen residues in 3D space
    using Gaussian-RBF distance weighting over C-alpha coordinates.
    """

    def __init__(self, d_model: int, sigma: float = 8.0, dropout: float = 0.2):
        super().__init__()
        self.sigma = sigma
        self.msg_proj = nn.Linear(d_model, d_model)
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ag_h: torch.Tensor, ag_ca: torch.Tensor, ag_valid_mask: torch.Tensor) -> torch.Tensor:
        dists = torch.cdist(ag_ca.float(), ag_ca.float())
        weights = torch.exp(-(dists ** 2) / (2.0 * (self.sigma ** 2)))

        valid_pair = ag_valid_mask.unsqueeze(1) & ag_valid_mask.unsqueeze(2)
        eye = torch.eye(ag_h.shape[1], device=ag_h.device, dtype=torch.bool).unsqueeze(0)
        weights = weights.masked_fill(~valid_pair | eye, 0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        neigh_msg = torch.bmm(weights.to(ag_h.dtype), self.msg_proj(ag_h))
        g = self.gate(torch.cat([ag_h, neigh_msg], dim=-1))
        out = ag_h + self.dropout(g * neigh_msg)
        return self.norm(out)


class BidirectionalCrossAttentionBlock(nn.Module):
    """One block of bidirectional Antigen <-> Antibody cross-attention + FFN."""

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.2):
        super().__init__()
        self.ag_to_ab = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ab_to_ag = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm_ag1 = nn.LayerNorm(d_model)
        self.norm_ab1 = nn.LayerNorm(d_model)
        self.norm_ag2 = nn.LayerNorm(d_model)
        self.norm_ab2 = nn.LayerNorm(d_model)

        self.ffn_ag = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.ffn_ab = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        ag_h: torch.Tensor,
        ab_h: torch.Tensor,
        ag_pad_mask: torch.Tensor,
        ab_pad_mask: torch.Tensor,
    ):
        ag_attn, _ = self.ag_to_ab(ag_h, ab_h, ab_h, key_padding_mask=ab_pad_mask)
        ab_attn, _ = self.ab_to_ag(ab_h, ag_h, ag_h, key_padding_mask=ag_pad_mask)

        ag_h = self.norm_ag1(ag_h + ag_attn)
        ab_h = self.norm_ab1(ab_h + ab_attn)

        ag_h = self.norm_ag2(ag_h + self.ffn_ag(ag_h))
        ab_h = self.norm_ab2(ab_h + self.ffn_ab(ab_h))
        return ag_h, ab_h


class AntibodyAntigenCoPredictor(nn.Module):
    """
    Tri-Task 3D-Aware Dual-Encoder + CDR-FiLM Conditioning + Bidirectional Cross-Attention
    + Pairwise Contact-Map Evidence model.
    """

    def __init__(
        self,
        ag_dim: int,
        ab_dim: int,
        geom_dim: int = 10,
        d_model: int = 256,
        d_pair: int = 64,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.3,
        use_cross_attention: bool = True,
        use_3d_features: bool = True,
        use_contact_map: bool = True,
        antigen_only: bool = False,
    ):
        super().__init__()
        self.antigen_only = antigen_only
        self.use_cross_attention = use_cross_attention and (not antigen_only)
        self.use_3d_features = use_3d_features
        self.use_contact_map = use_contact_map and (not antigen_only)
        self.d_pair = d_pair

        ag_in_dim = ag_dim + geom_dim if use_3d_features else ag_dim
        self.ag_proj = nn.Sequential(
            nn.Linear(ag_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        if use_3d_features:
            self.spatial_3d = Spatial3DLocalBlock(d_model, sigma=8.0, dropout=dropout)

        if not antigen_only:
            self.ab_proj = nn.Sequential(
                nn.Linear(ab_dim, d_model),
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
            )
            # 4 region types: 0=Framework, 1=CDR1, 2=CDR2, 3=CDR3
            self.cdr_emb = nn.Embedding(4, d_model)

            # CDR-focused FiLM modulation (gives strong antibody conditioning before cross-attention)
            self.ab_film = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model * 2),
            )
            self.film_norm = nn.LayerNorm(d_model)

            if self.use_cross_attention:
                self.blocks = nn.ModuleList([
                    BidirectionalCrossAttentionBlock(d_model, n_heads=n_heads, dropout=dropout)
                    for _ in range(n_layers)
                ])
            else:
                self.ag_fuse = nn.Linear(d_model * 2, d_model)

            if self.use_contact_map:
                self.ag_pair_proj = nn.Sequential(
                    nn.Linear(d_model, d_pair),
                    nn.LayerNorm(d_pair),
                    nn.GELU(),
                    nn.Linear(d_pair, d_pair),
                )
                self.ab_pair_proj = nn.Sequential(
                    nn.Linear(d_model, d_pair),
                    nn.LayerNorm(d_pair),
                    nn.GELU(),
                    nn.Linear(d_pair, d_pair),
                )
                self.pair_bias = nn.Parameter(torch.tensor(-2.5))
                self.ep_pair_fuse = nn.Sequential(
                    nn.Linear(d_model * 2 + 2, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                self.pa_pair_fuse = nn.Sequential(
                    nn.Linear(d_model * 2 + 2, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )

        self.epitope_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self.paratope_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        ag_emb: torch.Tensor,
        ab_emb: torch.Tensor,
        cdr_mask: torch.Tensor,
        ag_valid_mask: torch.Tensor,
        ab_valid_mask: torch.Tensor,
        ag_geom: Optional[torch.Tensor] = None,
        ag_ca: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if self.use_3d_features and ag_geom is not None:
            ag_in = torch.cat([ag_emb, ag_geom], dim=-1)
        else:
            ag_in = ag_emb

        ag_h = self.ag_proj(ag_in)
        if self.use_3d_features and ag_ca is not None:
            ag_h = self.spatial_3d(ag_h, ag_ca, ag_valid_mask)

        if self.antigen_only:
            ep_logits = self.epitope_head(ag_h).squeeze(-1)
            pa_logits = torch.zeros(ab_emb.shape[0], ab_emb.shape[1], device=ag_h.device, dtype=ep_logits.dtype)
            return ep_logits, pa_logits, None

        ab_h = self.ab_proj(ab_emb) + self.cdr_emb(cdr_mask.clamp(0, 3))

        # CDR-weighted antibody summary for FiLM modulation of antigen features
        cdr_weight = ((cdr_mask > 0) & ab_valid_mask).float()
        fallback_w = ab_valid_mask.float()
        use_cdr = (cdr_weight.sum(dim=1, keepdim=True) > 0).float()
        w = use_cdr * cdr_weight + (1.0 - use_cdr) * fallback_w
        w = (w / w.sum(dim=1, keepdim=True).clamp(min=1.0)).unsqueeze(-1).to(ab_h.dtype)
        ab_cdr_pool = (ab_h * w).sum(dim=1, keepdim=True)  # (B, 1, D)
        gamma, beta = self.ab_film(ab_cdr_pool).chunk(2, dim=-1)
        ag_h = self.film_norm(ag_h * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta)

        if self.use_cross_attention:
            ag_pad_mask = ~ag_valid_mask
            ab_pad_mask = ~ab_valid_mask
            for blk in self.blocks:
                ag_h, ab_h = blk(ag_h, ab_h, ag_pad_mask, ab_pad_mask)
        else:
            ag_h = F.gelu(self.ag_fuse(torch.cat([ag_h, ab_cdr_pool.expand_as(ag_h)], dim=-1)))

        contact_logits: Optional[torch.Tensor] = None
        if self.use_contact_map:
            ag_p = self.ag_pair_proj(ag_h)
            ab_p = self.ab_pair_proj(ab_h)
            contact_logits = torch.bmm(ag_p, ab_p.transpose(1, 2)) / math.sqrt(self.d_pair) + self.pair_bias

            c_for_ag = contact_logits.float().masked_fill(~ab_valid_mask.unsqueeze(1), -1e4)
            ag_max_c = c_for_ag.max(dim=-1, keepdim=True).values.clamp(min=-10.0, max=10.0)
            k_ab = min(5, ab_h.shape[1])
            ag_top_p = torch.sigmoid(c_for_ag).topk(k=k_ab, dim=-1).values.mean(dim=-1, keepdim=True)
            ag_attn_w = torch.softmax(c_for_ag, dim=-1).to(ab_h.dtype)
            ag_ctx = torch.bmm(ag_attn_w, ab_h)
            ag_h = ag_h + self.ep_pair_fuse(
                torch.cat([ag_h, ag_ctx, ag_max_c.to(ag_h.dtype), ag_top_p.to(ag_h.dtype)], dim=-1)
            )

            c_for_ab = contact_logits.float().masked_fill(~ag_valid_mask.unsqueeze(2), -1e4)
            ab_max_c = c_for_ab.max(dim=1).values.unsqueeze(-1).clamp(min=-10.0, max=10.0)
            k_ag = min(5, ag_h.shape[1])
            ab_top_p = torch.sigmoid(c_for_ab).topk(k=k_ag, dim=1).values.mean(dim=1).unsqueeze(-1)
            ab_attn_w = torch.softmax(c_for_ab.transpose(1, 2), dim=-1).to(ag_h.dtype)
            ab_ctx = torch.bmm(ab_attn_w, ag_h)
            ab_h = ab_h + self.pa_pair_fuse(
                torch.cat([ab_h, ab_ctx, ab_max_c.to(ab_h.dtype), ab_top_p.to(ab_h.dtype)], dim=-1)
            )

        ep_logits = self.epitope_head(ag_h).squeeze(-1)
        pa_logits = self.paratope_head(ab_h).squeeze(-1)
        return ep_logits, pa_logits, contact_logits
