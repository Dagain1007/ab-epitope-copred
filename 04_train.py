"""
Phase 3b: Mixed-precision Tri-Task + Contrastive Antibody-Decoy training script.
Trains:
  1. Epitope Focal Loss
  2. Paratope Focal Loss
  3. Hard-Negative-Mined Pairwise Contact Map Loss
  4. Contrastive Antibody-Decoy Specificity Loss (hard-negative same-antigen &
     cross-cluster decoy antibodies to prevent antigen-only shortcut learning).
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from model import AntibodyAntigenCoPredictor, FocalLoss, HardNegativeContactLoss


class ComplexDataset(Dataset):
    def __init__(self, jsonl_path: Path, h5_path: Path, enable_hard_decoys: bool = False):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.records = [json.loads(line) for line in f if line.strip()]
        self.h5_path = h5_path
        self._hf = None
        self.enable_hard_decoys = enable_hard_decoys
        self.hard_decoys: Dict[int, List[int]] = {}
        self.cross_cluster_indices: Dict[int, List[int]] = {}
        if enable_hard_decoys and len(self.records) > 1:
            self._build_decoy_index()

    def _build_decoy_index(self):
        ag_groups: Dict[int, List[int]] = {}
        ab_clusters = [rec.get("ab_cluster", i) for i, rec in enumerate(self.records)]
        ep_sets = [set(np.where(np.array(rec["epitope_labels"]) == 1)[0].tolist()) for rec in self.records]
        for i, rec in enumerate(self.records):
            ag_groups.setdefault(rec.get("ag_cluster", -1), []).append(i)

        n_hard = 0
        for i, rec in enumerate(self.records):
            ab_c = ab_clusters[i]
            ag_c = rec.get("ag_cluster", -1)
            # Same-antigen, different-antibody, low-epitope-overlap hard negatives
            cands = []
            for j in ag_groups.get(ag_c, []):
                if j == i or ab_clusters[j] == ab_c:
                    continue
                if len(rec["ag_seq"]) == len(self.records[j]["ag_seq"]):
                    jacc = len(ep_sets[i] & ep_sets[j]) / max(1, len(ep_sets[i] | ep_sets[j]))
                    if jacc < 0.30:
                        cands.append(j)
                else:
                    cands.append(j)
            if cands:
                self.hard_decoys[i] = cands
                n_hard += 1
        print(f"Built hard-negative decoy index: {n_hard}/{len(self.records)} train complexes have same-antigen multi-antibody decoys.")

    def _get_h5(self):
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r")
        return self._hf

    def __len__(self) -> int:
        return len(self.records)

    def _load_ab(self, idx: int):
        rec = self.records[idx]
        hf = self._get_h5()
        grp = hf[rec["complex_id"]]
        ab_emb = torch.from_numpy(grp["ab_emb"][:].astype(np.float32))
        cdr = torch.tensor(rec["cdr_mask"], dtype=torch.long)
        return ab_emb, cdr

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        hf = self._get_h5()
        grp = hf[rec["complex_id"]]
        ag_emb = torch.from_numpy(grp["ag_emb"][:].astype(np.float32))
        ab_emb = torch.from_numpy(grp["ab_emb"][:].astype(np.float32))
        ag_geom = torch.from_numpy(grp["ag_geom"][:].astype(np.float32)) if "ag_geom" in grp else torch.zeros(ag_emb.shape[0], 10)
        ag_ca = torch.from_numpy(grp["ag_ca"][:].astype(np.float32)) if "ag_ca" in grp else torch.zeros(ag_emb.shape[0], 3)
        ag_rsa = torch.from_numpy(grp["ag_rsa"][:].astype(np.float32)) if "ag_rsa" in grp else torch.ones(ag_emb.shape[0])
        cdr = torch.tensor(rec["cdr_mask"], dtype=torch.long)
        ep = torch.tensor(rec["epitope_labels"], dtype=torch.float32)
        pa = torch.tensor(rec["paratope_labels"], dtype=torch.float32)
        pairs = rec.get("contact_pairs", [])

        decoy_ab, decoy_cdr = None, None
        if self.enable_hard_decoys and len(self.records) > 1:
            if idx in self.hard_decoys and random.random() < 0.70:
                d_idx = random.choice(self.hard_decoys[idx])
            else:
                my_ab = rec.get("ab_cluster", idx)
                for _ in range(10):
                    d_idx = random.randrange(len(self.records))
                    if d_idx != idx and self.records[d_idx].get("ab_cluster", d_idx) != my_ab:
                        break
                else:
                    d_idx = (idx + 1) % len(self.records)
            decoy_ab, decoy_cdr = self._load_ab(d_idx)

        return ag_emb, ab_emb, ag_geom, ag_ca, ag_rsa, cdr, ep, pa, pairs, rec["complex_id"], decoy_ab, decoy_cdr


def collate_complexes(batch):
    ag_lens = [b[0].shape[0] for b in batch]
    ab_lens = [b[1].shape[0] for b in batch]
    max_ag, max_ab = max(ag_lens), max(ab_lens)
    ag_dim, ab_dim = batch[0][0].shape[1], batch[0][1].shape[1]
    geom_dim = batch[0][2].shape[1]
    bs = len(batch)

    ag_emb = torch.zeros(bs, max_ag, ag_dim)
    ab_emb = torch.zeros(bs, max_ab, ab_dim)
    ag_geom = torch.zeros(bs, max_ag, geom_dim)
    ag_ca = torch.zeros(bs, max_ag, 3)
    ag_rsa = torch.zeros(bs, max_ag)
    cdr = torch.zeros(bs, max_ab, dtype=torch.long)
    ep = torch.zeros(bs, max_ag)
    pa = torch.zeros(bs, max_ab)
    cmap = torch.zeros(bs, max_ag, max_ab)
    ag_mask = torch.zeros(bs, max_ag, dtype=torch.bool)
    ab_mask = torch.zeros(bs, max_ab, dtype=torch.bool)
    cids = []

    has_decoy = batch[0][10] is not None
    if has_decoy:
        max_dab = max(b[10].shape[0] for b in batch)
        dab_emb = torch.zeros(bs, max_dab, ab_dim)
        dcdr = torch.zeros(bs, max_dab, dtype=torch.long)
        dab_mask = torch.zeros(bs, max_dab, dtype=torch.bool)
    else:
        dab_emb, dcdr, dab_mask = None, None, None

    for i, (a_e, b_e, a_g, a_c, a_r, c, e_l, p_l, pairs, cid, d_ab, d_c) in enumerate(batch):
        la, lb = a_e.shape[0], b_e.shape[0]
        ag_emb[i, :la] = a_e
        ab_emb[i, :lb] = b_e
        ag_geom[i, :la] = a_g[:la]
        ag_ca[i, :la] = a_c[:la]
        ag_rsa[i, :la] = a_r[:la]
        cdr[i, :lb] = c[:lb]
        ep[i, :la] = e_l[:la]
        pa[i, :lb] = p_l[:lb]
        ag_mask[i, :la] = True
        ab_mask[i, :lb] = True
        for ag_i, ab_j in pairs:
            if ag_i < la and ab_j < lb:
                cmap[i, ag_i, ab_j] = 1.0
        if has_decoy and d_ab is not None:
            ldb = d_ab.shape[0]
            dab_emb[i, :ldb] = d_ab
            dcdr[i, :ldb] = d_c[:ldb]
            dab_mask[i, :ldb] = True
        cids.append(cid)

    return ag_emb, ab_emb, ag_geom, ag_ca, ag_rsa, cdr, ep, pa, cmap, ag_mask, ab_mask, cids, dab_emb, dcdr, dab_mask


def contrastive_decoy_loss(
    ep_logits_cog: torch.Tensor,
    ep_logits_decoy: torch.Tensor,
    ep_targets: torch.Tensor,
    ag_mask: torch.Tensor,
    margin: float = 0.5,
) -> torch.Tensor:
    """
    Mean-centered (rank-sensitive) contrastive antibody-specificity loss.
    Centering logits per antigen prevents the model from cheating via a global
    per-antibody scalar offset, forcing spatial probability redistribution on
    the antigen surface when the query antibody changes.
    """
    valid_f = ag_mask.float()
    denom = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    cog_f = ep_logits_cog.float()
    dec_f = ep_logits_decoy.float()

    cog_centered = cog_f - (cog_f * valid_f).sum(dim=1, keepdim=True) / denom
    dec_centered = dec_f - (dec_f * valid_f).sum(dim=1, keepdim=True) / denom

    pos_mask = (ep_targets > 0.5) & ag_mask
    if not pos_mask.any():
        return ep_logits_cog.new_tensor(0.0, dtype=torch.float32)

    z_cog = cog_centered[pos_mask]
    z_dec = dec_centered[pos_mask]
    return F.softplus(z_dec - z_cog + margin).mean()


@torch.no_grad()
def evaluate_loader(model, loader, device) -> Tuple[float, float, float]:
    """Compute Per-Complex Macro Mean Val Epitope AUROC, Epitope AUPRC, and Paratope AUPRC."""
    model.eval()
    ep_aurocs, ep_auprcs, pa_auprcs = [], [], []
    for batch in loader:
        ag_emb, ab_emb, ag_geom, ag_ca, _, cdr, ep, pa, _, ag_mask, ab_mask = batch[:11]
        ag_emb, ab_emb = ag_emb.to(device), ab_emb.to(device)
        ag_geom, ag_ca = ag_geom.to(device), ag_ca.to(device)
        cdr, ag_mask, ab_mask = cdr.to(device), ag_mask.to(device), ab_mask.to(device)
        ep_logits, pa_logits, _ = model(ag_emb, ab_emb, cdr, ag_mask, ab_mask, ag_geom=ag_geom, ag_ca=ag_ca)
        ep_probs = torch.sigmoid(ep_logits).cpu().numpy()
        pa_probs = torch.sigmoid(pa_logits).cpu().numpy()
        ag_m = ag_mask.cpu().numpy()
        ab_m = ab_mask.cpu().numpy()
        ep_np = ep.numpy()
        pa_np = pa.numpy()

        for b in range(ep_probs.shape[0]):
            y_e = ep_np[b, ag_m[b]].astype(int)
            p_e = ep_probs[b, ag_m[b]]
            if len(np.unique(y_e)) >= 2:
                ep_aurocs.append(float(roc_auc_score(y_e, p_e)))
                ep_auprcs.append(float(average_precision_score(y_e, p_e)))
            y_p = pa_np[b, ab_m[b]].astype(int)
            p_p = pa_probs[b, ab_m[b]]
            if len(np.unique(y_p)) >= 2:
                pa_auprcs.append(float(average_precision_score(y_p, p_p)))

    mean_auroc = float(np.mean(ep_aurocs)) if ep_aurocs else 0.5
    mean_auprc = float(np.mean(ep_auprcs)) if ep_auprcs else 0.0
    mean_pa_auprc = float(np.mean(pa_auprcs)) if pa_auprcs else 0.0
    return mean_auroc, mean_auprc, mean_pa_auprc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", type=Path, default=Path("research_ab_epitope/data/splits"))
    parser.add_argument("--h5_path", type=Path, default=Path("research_ab_epitope/data/embeddings_esm_ab.h5"))
    parser.add_argument("--out_dir", type=Path, default=Path("research_ab_epitope/checkpoints"))
    parser.add_argument("--ckpt_name", type=str, default="best_model.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lambda_paratope", type=float, default=0.5)
    parser.add_argument("--lambda_contact", type=float, default=0.05)
    parser.add_argument("--lambda_contrast", type=float, default=0.05)
    parser.add_argument("--contrast_margin", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_cross_attn", action="store_true")
    parser.add_argument("--no_3d", action="store_true")
    parser.add_argument("--no_contact_map", action="store_true")
    parser.add_argument("--antigen_only", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    use_contrast = (not args.antigen_only) and (args.lambda_contrast > 0.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = ComplexDataset(args.splits_dir / "train.jsonl", args.h5_path, enable_hard_decoys=use_contrast)
    val_ds = ComplexDataset(args.splits_dir / "val.jsonl", args.h5_path, enable_hard_decoys=False)

    ag_dim = train_ds[0][0].shape[1]
    ab_dim = train_ds[0][1].shape[1]
    geom_dim = train_ds[0][2].shape[1]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_complexes)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_complexes)

    model = AntibodyAntigenCoPredictor(
        ag_dim=ag_dim,
        ab_dim=ab_dim,
        geom_dim=geom_dim,
        dropout=args.dropout,
        use_cross_attention=not args.no_cross_attn,
        use_3d_features=not args.no_3d,
        use_contact_map=not args.no_contact_map,
        antigen_only=args.antigen_only,
    ).to(device)

    criterion_1d = FocalLoss(alpha=0.75, gamma=2.0)
    criterion_pair = HardNegativeContactLoss(neg_ratio=10, min_neg=128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_auprc = -1.0
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            ag_emb, ab_emb, ag_geom, ag_ca, _, cdr, ep, pa, cmap, ag_mask, ab_mask, _, dab_emb, dcdr, dab_mask = batch
            ag_emb, ab_emb = ag_emb.to(device), ab_emb.to(device)
            ag_geom, ag_ca = ag_geom.to(device), ag_ca.to(device)
            cdr, ep, pa, cmap = cdr.to(device), ep.to(device), pa.to(device), cmap.to(device)
            ag_mask, ab_mask = ag_mask.to(device), ab_mask.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                ep_logits, pa_logits, c_logits = model(
                    ag_emb, ab_emb, cdr, ag_mask, ab_mask, ag_geom=ag_geom, ag_ca=ag_ca
                )
                loss = criterion_1d(ep_logits, ep, ag_mask)
                if not args.antigen_only and args.lambda_paratope > 0.0:
                    loss = loss + args.lambda_paratope * criterion_1d(pa_logits, pa, ab_mask)
                if c_logits is not None and args.lambda_contact > 0.0:
                    pair_mask = ag_mask.unsqueeze(2) & ab_mask.unsqueeze(1)
                    loss = loss + args.lambda_contact * criterion_pair(c_logits, cmap, pair_mask)
                if use_contrast and dab_emb is not None:
                    dab_emb = dab_emb.to(device)
                    dcdr = dcdr.to(device)
                    dab_mask = dab_mask.to(device)
                    ep_decoy, _, _ = model(
                        ag_emb, dab_emb, dcdr, ag_mask, dab_mask, ag_geom=ag_geom, ag_ca=ag_ca
                    )
                    loss = loss + args.lambda_contrast * contrastive_decoy_loss(
                        ep_logits, ep_decoy, ep, ag_mask, margin=args.contrast_margin
                    )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())

        scheduler.step()
        val_auroc, val_auprc, val_pa_auprc = evaluate_loader(model, val_loader, device)
        print(
            f"Epoch {epoch:02d} | Loss: {total_loss / max(1, len(train_loader)):.4f} | "
            f"Macro Val Ep-AUROC: {val_auroc:.4f} | Ep-AUPRC: {val_auprc:.4f} | Pa-AUPRC: {val_pa_auprc:.4f}"
        )
        if val_auprc > best_auprc:
            best_auprc = val_auprc
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), args.out_dir / args.ckpt_name)
            meta = {
                "ag_dim": ag_dim,
                "ab_dim": ab_dim,
                "geom_dim": geom_dim,
                "use_cross_attention": not args.no_cross_attn,
                "use_3d_features": not args.no_3d,
                "use_contact_map": not args.no_contact_map,
                "antigen_only": args.antigen_only,
                "lambda_paratope": args.lambda_paratope,
                "lambda_contact": args.lambda_contact,
                "lambda_contrast": args.lambda_contrast if use_contrast else 0.0,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "best_val_auprc": best_auprc,
            }
            (args.out_dir / f"{args.ckpt_name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"  -> Saved best checkpoint ({args.ckpt_name}, Macro Val Ep-AUPRC={best_auprc:.4f})")
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
                break


if __name__ == "__main__":
    main()
