"""
Phase 4a: Evaluate trained AntibodyAntigenCoPredictor across all 4 test splits
and compute AUROC, AUPRC, MCC, F1, Precision, Recall, and Specificity.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from model import AntibodyAntigenCoPredictor
from importlib import import_module

train_mod = import_module("04_train")
ComplexDataset = train_mod.ComplexDataset
collate_complexes = train_mod.collate_complexes


@torch.no_grad()
def evaluate_split(model, jsonl_path: Path, h5_path: Path, device: torch.device, threshold: float = 0.5):
    ds = ComplexDataset(jsonl_path, h5_path)
    if len(ds) == 0:
        return None
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_complexes)

    model.eval()
    all_y, all_p = [], []
    for ag_emb, ab_emb, cdr, ep, _, ag_mask, ab_mask in loader:
        ag_emb, ab_emb = ag_emb.to(device), ab_emb.to(device)
        cdr, ag_mask, ab_mask = cdr.to(device), ag_mask.to(device), ab_mask.to(device)
        ep_logits, _ = model(ag_emb, ab_emb, cdr, ag_mask, ab_mask)
        all_p.append(torch.sigmoid(ep_logits)[ag_mask].cpu().numpy())
        all_y.append(ep[ag_mask.cpu()].numpy())

    y_true = np.concatenate(all_y).astype(int)
    y_prob = np.concatenate(all_p)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "n_complexes": len(ds),
        "n_residues": len(y_true),
        "pos_rate": float(y_true.mean()),
        "AUROC": float(roc_auc_score(y_true, y_prob)),
        "AUPRC": float(average_precision_score(y_true, y_prob)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(tn / max(1, tn + fp)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", type=Path, default=Path("research_ab_epitope/data/splits"))
    parser.add_argument("--h5_path", type=Path, default=Path("research_ab_epitope/data/embeddings.h5"))
    parser.add_argument("--ckpt", type=Path, default=Path("research_ab_epitope/checkpoints/best_model.pt"))
    parser.add_argument("--out_csv", type=Path, default=Path("research_ab_epitope/results/metrics_summary.csv"))
    parser.add_argument("--no_cross_attn", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = ComplexDataset(args.splits_dir / "val.jsonl", args.h5_path)
    ag_dim, ab_dim = val_ds[0][0].shape[1], val_ds[0][1].shape[1]

    model = AntibodyAntigenCoPredictor(
        ag_dim=ag_dim,
        ab_dim=ab_dim,
        use_cross_attention=not args.no_cross_attn,
    ).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    split_names = [
        "val",
        "test_unseen_antigen",
        "test_unseen_antibody",
        "test_both_unseen",
        "test_time_split",
    ]
    rows = []
    for name in split_names:
        path = args.splits_dir / f"{name}.jsonl"
        if not path.exists():
            continue
        res = evaluate_split(model, path, args.h5_path, device, threshold=args.threshold)
        if res is not None:
            res["split"] = name
            rows.append(res)
            print(f"[{name}] AUROC={res['AUROC']:.4f} | AUPRC={res['AUPRC']:.4f} | MCC={res['MCC']:.4f} | F1={res['F1']:.4f}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"Saved evaluation summary to {args.out_csv}")


if __name__ == "__main__":
    main()
