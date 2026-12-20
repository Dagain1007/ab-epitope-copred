"""
Phase 4a: Evaluate trained AntibodyAntigenCoPredictor across all 4 test splits
with automatic validation-set threshold tuning for MCC/F1 and ablation logging.
"""

import argparse
from importlib import import_module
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

train_mod = import_module("04_train")
ComplexDataset = train_mod.ComplexDataset
collate_complexes = train_mod.collate_complexes


@torch.no_grad()
def predict_split(model, jsonl_path: Path, h5_path: Path, device: torch.device):
    ds = ComplexDataset(jsonl_path, h5_path)
    if len(ds) == 0:
        return None, None, 0
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_complexes)

    model.eval()
    all_y, all_p = [], []
    for ag_emb, ab_emb, ag_geom, ag_ca, cdr, ep, _, ag_mask, ab_mask in loader:
        ag_emb, ab_emb = ag_emb.to(device), ab_emb.to(device)
        ag_geom, ag_ca = ag_geom.to(device), ag_ca.to(device)
        cdr, ag_mask, ab_mask = cdr.to(device), ag_mask.to(device), ab_mask.to(device)
        ep_logits, _ = model(ag_emb, ab_emb, cdr, ag_mask, ab_mask, ag_geom=ag_geom, ag_ca=ag_ca)
        all_p.append(torch.sigmoid(ep_logits)[ag_mask].cpu().numpy())
        all_y.append(ep[ag_mask.cpu()].numpy())

    return np.concatenate(all_y).astype(int), np.concatenate(all_p), len(ds)


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select probability threshold maximizing MCC on the validation set."""
    best_th, best_mcc = 0.5, -1.0
    for th in np.arange(0.10, 0.91, 0.02):
        y_pred = (y_prob >= th).astype(int)
        mcc = matthews_corrcoef(y_true, y_pred)
        if mcc > best_mcc:
            best_mcc = mcc
            best_th = float(th)
    return best_th


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_complexes: int, threshold: float):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n_complexes": n_complexes,
        "n_residues": len(y_true),
        "pos_rate": float(y_true.mean()),
        "threshold": float(threshold),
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
    parser.add_argument("--run_name", type=str, default="Full_Model")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--no_cross_attn", action="store_true")
    parser.add_argument("--no_3d", action="store_true")
    parser.add_argument("--threshold", type=float, default=None, help="Fixed threshold; if omitted, tuned on val set")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = ComplexDataset(args.splits_dir / "val.jsonl", args.h5_path)
    ag_dim, ab_dim = val_ds[0][0].shape[1], val_ds[0][1].shape[1]

    model = AntibodyAntigenCoPredictor(
        ag_dim=ag_dim,
        ab_dim=ab_dim,
        use_cross_attention=not args.no_cross_attn,
        use_3d_features=not args.no_3d,
    ).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    # Tune threshold on validation set if not explicitly provided
    val_y, val_p, _ = predict_split(model, args.splits_dir / "val.jsonl", args.h5_path, device)
    best_th = args.threshold if args.threshold is not None else find_best_threshold(val_y, val_p)
    print(f"[{args.run_name}] Using threshold = {best_th:.2f}")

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
        y_true, y_prob, n_c = predict_split(model, path, args.h5_path, device)
        if y_true is None or len(np.unique(y_true)) < 2:
            continue
        res = compute_metrics(y_true, y_prob, n_c, threshold=best_th)
        res["run_name"] = args.run_name
        res["split"] = name
        rows.append(res)
        print(f"  [{name}] AUROC={res['AUROC']:.4f} | AUPRC={res['AUPRC']:.4f} | MCC={res['MCC']:.4f} | F1={res['F1']:.4f}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if args.append and args.out_csv.exists():
        old_df = pd.read_csv(args.out_csv)
        new_df = pd.concat([old_df, new_df], ignore_index=True)
    new_df.to_csv(args.out_csv, index=False)
    print(f"Saved evaluation summary to {args.out_csv}")


if __name__ == "__main__":
    main()
