"""
Phase 3b: Mixed-precision training script for AntibodyAntigenCoPredictor on Kaggle GPU.
"""

import argparse
import json
from pathlib import Path
from typing import List

import h5py
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from model import AntibodyAntigenCoPredictor, FocalLoss


class ComplexDataset(Dataset):
    def __init__(self, jsonl_path: Path, h5_path: Path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.records = [json.loads(line) for line in f if line.strip()]
        self.h5_path = h5_path
        self._hf = None

    def _get_h5(self):
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r")
        return self._hf

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        hf = self._get_h5()
        grp = hf[rec["complex_id"]]
        ag_emb = torch.from_numpy(grp["ag_emb"][:].astype(np.float32))
        ab_emb = torch.from_numpy(grp["ab_emb"][:].astype(np.float32))
        ag_geom = torch.from_numpy(grp["ag_geom"][:].astype(np.float32)) if "ag_geom" in grp else torch.zeros(ag_emb.shape[0], 8)
        ag_ca = torch.from_numpy(grp["ag_ca"][:].astype(np.float32)) if "ag_ca" in grp else torch.zeros(ag_emb.shape[0], 3)
        cdr = torch.tensor(rec["cdr_mask"], dtype=torch.long)
        ep = torch.tensor(rec["epitope_labels"], dtype=torch.float32)
        pa = torch.tensor(rec["paratope_labels"], dtype=torch.float32)
        return ag_emb, ab_emb, ag_geom, ag_ca, cdr, ep, pa


def collate_complexes(batch):
    ag_lens = [b[0].shape[0] for b in batch]
    ab_lens = [b[1].shape[0] for b in batch]
    max_ag, max_ab = max(ag_lens), max(ab_lens)
    ag_dim, ab_dim = batch[0][0].shape[1], batch[0][1].shape[1]
    bs = len(batch)

    ag_emb = torch.zeros(bs, max_ag, ag_dim)
    ab_emb = torch.zeros(bs, max_ab, ab_dim)
    ag_geom = torch.zeros(bs, max_ag, batch[0][2].shape[1])
    ag_ca = torch.zeros(bs, max_ag, 3)
    cdr = torch.zeros(bs, max_ab, dtype=torch.long)
    ep = torch.zeros(bs, max_ag)
    pa = torch.zeros(bs, max_ab)
    ag_mask = torch.zeros(bs, max_ag, dtype=torch.bool)
    ab_mask = torch.zeros(bs, max_ab, dtype=torch.bool)

    for i, (a_e, b_e, a_g, a_c, c, e_l, p_l) in enumerate(batch):
        la, lb = a_e.shape[0], b_e.shape[0]
        ag_emb[i, :la] = a_e
        ab_emb[i, :lb] = b_e
        ag_geom[i, :la] = a_g[:la]
        ag_ca[i, :la] = a_c[:la]
        cdr[i, :lb] = c[:lb]
        ep[i, :la] = e_l[:la]
        pa[i, :lb] = p_l[:lb]
        ag_mask[i, :la] = True
        ab_mask[i, :lb] = True

    return ag_emb, ab_emb, ag_geom, ag_ca, cdr, ep, pa, ag_mask, ab_mask


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    all_y, all_p = [], []
    for ag_emb, ab_emb, ag_geom, ag_ca, cdr, ep, _, ag_mask, ab_mask in loader:
        ag_emb, ab_emb = ag_emb.to(device), ab_emb.to(device)
        ag_geom, ag_ca = ag_geom.to(device), ag_ca.to(device)
        cdr, ag_mask, ab_mask = cdr.to(device), ag_mask.to(device), ab_mask.to(device)
        ep_logits, _ = model(ag_emb, ab_emb, cdr, ag_mask, ab_mask, ag_geom=ag_geom, ag_ca=ag_ca)
        probs = torch.sigmoid(ep_logits)[ag_mask].cpu().numpy()
        y_true = ep[ag_mask.cpu()].numpy()
        all_p.append(probs)
        all_y.append(y_true)
    y = np.concatenate(all_y)
    p = np.concatenate(all_p)
    return roc_auc_score(y, p), average_precision_score(y, p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", type=Path, default=Path("research_ab_epitope/data/splits"))
    parser.add_argument("--h5_path", type=Path, default=Path("research_ab_epitope/data/embeddings.h5"))
    parser.add_argument("--out_dir", type=Path, default=Path("research_ab_epitope/checkpoints"))
    parser.add_argument("--ckpt_name", type=str, default="best_model.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lambda_paratope", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_cross_attn", action="store_true")
    parser.add_argument("--no_3d", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = ComplexDataset(args.splits_dir / "train.jsonl", args.h5_path)
    val_ds = ComplexDataset(args.splits_dir / "val.jsonl", args.h5_path)

    ag_dim = train_ds[0][0].shape[1]
    ab_dim = train_ds[0][1].shape[1]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_complexes)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_complexes)

    model = AntibodyAntigenCoPredictor(
        ag_dim=ag_dim,
        ab_dim=ab_dim,
        dropout=args.dropout,
        use_cross_attention=not args.no_cross_attn,
        use_3d_features=not args.no_3d,
    ).to(device)
    criterion = FocalLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_auprc = -1.0
    no_improve = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for ag_emb, ab_emb, ag_geom, ag_ca, cdr, ep, pa, ag_mask, ab_mask in train_loader:
            ag_emb, ab_emb = ag_emb.to(device), ab_emb.to(device)
            ag_geom, ag_ca = ag_geom.to(device), ag_ca.to(device)
            cdr, ep, pa = cdr.to(device), ep.to(device), pa.to(device)
            ag_mask, ab_mask = ag_mask.to(device), ab_mask.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                ep_logits, pa_logits = model(ag_emb, ab_emb, cdr, ag_mask, ab_mask, ag_geom=ag_geom, ag_ca=ag_ca)
                loss_ep = criterion(ep_logits, ep, ag_mask)
                loss_pa = criterion(pa_logits, pa, ab_mask)
                loss = loss_ep + args.lambda_paratope * loss_pa

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())

        scheduler.step()
        val_auroc, val_auprc = evaluate_loader(model, val_loader, device)
        print(f"Epoch {epoch:02d} | Loss: {total_loss/max(1,len(train_loader)):.4f} | Val AUROC: {val_auroc:.4f} | Val AUPRC: {val_auprc:.4f}")
        if val_auprc > best_auprc:
            best_auprc = val_auprc
            no_improve = 0
            torch.save(model.state_dict(), args.out_dir / args.ckpt_name)
            print(f"  -> Saved best checkpoint ({args.ckpt_name}, Val AUPRC={best_auprc:.4f})")
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
                break


if __name__ == "__main__":
    main()
