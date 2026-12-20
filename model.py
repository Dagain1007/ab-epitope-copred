"""
Phase 3a: Multi-task Antibody-Antigen Epitope-Paratope Co-Prediction Model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary Focal Loss with mask support for padded sequences."""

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


class BidirectionalCrossAttentionBlock(nn.Module):
    """One block of bidirectional Antigen <-> Antibody cross-attention + FFN."""

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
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
    Dual-encoder + Bidirectional Cross-Attention model predicting
    per-residue Epitope (Antigen) and Paratope (Antibody) probabilities.
    """

    def __init__(
        self,
        ag_dim: int,
        ab_dim: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.2,
        use_cross_attention: bool = True,
    ):
        super().__init__()
        self.use_cross_attention = use_cross_attention

        self.ag_proj = nn.Sequential(
            nn.Linear(ag_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.ab_proj = nn.Sequential(
            nn.Linear(ab_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        # 4 region types: 0=Framework, 1=CDR1, 2=CDR2, 3=CDR3
        self.cdr_emb = nn.Embedding(4, d_model)

        if use_cross_attention:
            self.blocks = nn.ModuleList([
                BidirectionalCrossAttentionBlock(d_model, n_heads=n_heads, dropout=dropout)
                for _ in range(n_layers)
            ])
        else:
            # Concatenation ablation baseline (no cross-attention)
            self.ag_fuse = nn.Linear(d_model * 2, d_model)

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
    ):
        ag_h = self.ag_proj(ag_emb)
        ab_h = self.ab_proj(ab_emb) + self.cdr_emb(cdr_mask.clamp(0, 3))

        if self.use_cross_attention:
            ag_pad_mask = ~ag_valid_mask
            ab_pad_mask = ~ab_valid_mask
            for blk in self.blocks:
                ag_h, ab_h = blk(ag_h, ab_h, ag_pad_mask, ab_pad_mask)
        else:
            ab_valid_f = ab_valid_mask.unsqueeze(-1).float()
            ab_pool = (ab_h * ab_valid_f).sum(dim=1, keepdim=True) / ab_valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            ag_h = F.gelu(self.ag_fuse(torch.cat([ag_h, ab_pool.expand_as(ag_h)], dim=-1)))

        ep_logits = self.epitope_head(ag_h).squeeze(-1)
        pa_logits = self.paratope_head(ab_h).squeeze(-1)
        return ep_logits, pa_logits
