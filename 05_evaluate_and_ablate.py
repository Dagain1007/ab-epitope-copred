"""
Phase 4a: Comprehensive evaluation & ablation suite for AntibodyAntigenCoPredictor.
Computes:
  - Per-Complex Macro Mean +/- Std (AUROC, AUPRC, MCC, F1, Precision, Recall, Specificity, Top10_Prec, Top20_Recall)
  - Surface-Only (RSA >= 0.05) Per-Complex Macro Epitope metrics
  - Per-Complex Macro Paratope metrics (Fv residues)
  - Micro-Pooled metrics for comparability
  - Per-complex score exports (for paired Wilcoxon signed-rank tests)
  - Antibody-Swap / Decoy Specificity Test (--run_swap_test)
"""

import argparse
import json
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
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


def _safe_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Optional[dict]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    order = np.argsort(-y_prob)
    top10 = y_true[order[: min(10, len(y_true))]]
    top20 = y_true[order[: min(20, len(y_true))]]
    total_pos = max(1, int(y_true.sum()))
    return {
        "AUROC": float(roc_auc_score(y_true, y_prob)),
        "AUPRC": float(average_precision_score(y_true, y_prob)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(tn / max(1, tn + fp)),
        "Top10_Prec": float(top10.mean()),
        "Top20_Recall": float(top20.sum() / total_pos),
    }


@torch.no_grad()
def predict_complexes(model, jsonl_path: Path, h5_path: Path, device: torch.device) -> List[dict]:
    ds = ComplexDataset(jsonl_path, h5_path)
    if len(ds) == 0:
        return []
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_complexes)

    model.eval()
    results = []
    for batch in loader:
        ag_emb, ab_emb, ag_geom, ag_ca, ag_rsa, cdr, ep, pa, cmap, ag_mask, ab_mask, cids = batch[:12]
        ag_emb, ab_emb = ag_emb.to(device), ab_emb.to(device)
        ag_geom, ag_ca = ag_geom.to(device), ag_ca.to(device)
        cdr, ag_mask, ab_mask = cdr.to(device), ag_mask.to(device), ab_mask.to(device)
        ep_logits, pa_logits, c_logits = model(ag_emb, ab_emb, cdr, ag_mask, ab_mask, ag_geom=ag_geom, ag_ca=ag_ca)
        ep_p = torch.sigmoid(ep_logits).cpu().numpy()
        pa_p = torch.sigmoid(pa_logits).cpu().numpy()
        c_p = torch.sigmoid(c_logits).cpu().numpy() if c_logits is not None else None
        ag_m = ag_mask.cpu().numpy()
        ab_m = ab_mask.cpu().numpy()
        ep_y = ep.numpy()
        pa_y = pa.numpy()
        cmap_y = cmap.numpy()
        rsa_np = ag_rsa.numpy()

        for b, cid in enumerate(cids):
            cm_auc, cm_prc = np.nan, np.nan
            if c_p is not None:
                la = int(ag_m[b].sum())
                lb = int(ab_m[b].sum())
                yt_c = cmap_y[b, :la, :lb].ravel().astype(int)
                yp_c = c_p[b, :la, :lb].ravel()
                if len(np.unique(yt_c)) >= 2:
                    cm_auc = float(roc_auc_score(yt_c, yp_c))
                    cm_prc = float(average_precision_score(yt_c, yp_c))
            results.append({
                "complex_id": cid,
                "ep_y": ep_y[b, ag_m[b]].astype(int),
                "ep_p": ep_p[b, ag_m[b]],
                "ag_rsa": rsa_np[b, ag_m[b]],
                "pa_y": pa_y[b, ab_m[b]].astype(int),
                "pa_p": pa_p[b, ab_m[b]],
                "cmap_auroc": cm_auc,
                "cmap_auprc": cm_prc,
            })
    return results


def find_best_threshold(preds: List[dict], key_y: str = "ep_y", key_p: str = "ep_p") -> float:
    """Select probability threshold maximizing Per-Complex Mean MCC on validation set."""
    best_th, best_mcc = 0.5, -1.0
    for th in np.arange(0.10, 0.91, 0.02):
        mccs = []
        for item in preds:
            y, p = item[key_y], item[key_p]
            if len(np.unique(y)) < 2:
                continue
            mccs.append(matthews_corrcoef(y, (p >= th).astype(int)))
        mean_mcc = float(np.mean(mccs)) if mccs else -1.0
        if mean_mcc > best_mcc:
            best_mcc = mean_mcc
            best_th = float(th)
    return best_th


def summarize_split(
    preds: List[dict],
    ep_th: float,
    pa_th: float,
    run_name: str,
    split_name: str,
    seed: int,
    rsa_cutoff: float = 0.05,
    antigen_only: bool = False,
) -> Tuple[Optional[dict], List[dict]]:
    if not preds:
        return None, []

    ep_rows, surf_rows, pa_rows = [], [], []
    per_complex_rows = []
    all_ep_y, all_ep_p = [], []

    for item in preds:
        y_e, p_e, rsa = item["ep_y"], item["ep_p"], item["ag_rsa"]
        all_ep_y.append(y_e)
        all_ep_p.append(p_e)

        m_ep = _safe_binary_metrics(y_e, p_e, ep_th)
        if m_ep is not None:
            ep_rows.append(m_ep)

        surf_idx = rsa >= rsa_cutoff
        m_surf = _safe_binary_metrics(y_e[surf_idx], p_e[surf_idx], ep_th) if surf_idx.sum() > 0 else None
        if m_surf is not None:
            surf_rows.append(m_surf)

        m_pa = None if antigen_only else _safe_binary_metrics(item["pa_y"], item["pa_p"], pa_th)
        if m_pa is not None:
            pa_rows.append(m_pa)

        if m_ep is not None:
            per_complex_rows.append({
                "run_name": run_name,
                "seed": seed,
                "split": split_name,
                "complex_id": item["complex_id"],
                "ep_auroc": m_ep["AUROC"],
                "ep_auprc": m_ep["AUPRC"],
                "ep_mcc": m_ep["MCC"],
                "ep_f1": m_ep["F1"],
                "top10_prec": m_ep["Top10_Prec"],
                "top20_recall": m_ep["Top20_Recall"],
                "surf_auroc": m_surf["AUROC"] if m_surf else np.nan,
                "surf_auprc": m_surf["AUPRC"] if m_surf else np.nan,
                "pa_auroc": m_pa["AUROC"] if m_pa else np.nan,
                "pa_auprc": m_pa["AUPRC"] if m_pa else np.nan,
                "pa_mcc": m_pa["MCC"] if m_pa else np.nan,
            })

    if not ep_rows:
        return None, []

    cat_y = np.concatenate(all_ep_y)
    cat_p = np.concatenate(all_ep_p)

    def _agg(rows: List[dict], key: str) -> Tuple[float, float]:
        vals = [r[key] for r in rows]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (np.nan, np.nan)

    summary = {
        "run_name": run_name,
        "seed": seed,
        "split": split_name,
        "n_complexes": len(ep_rows),
        "n_residues": int(len(cat_y)),
        "pos_rate": float(cat_y.mean()),
        "ep_threshold": float(ep_th),
        "pa_threshold": float(pa_th),
        # Primary: Per-Complex Macro Epitope metrics
        "AUROC": _agg(ep_rows, "AUROC")[0],
        "AUROC_std": _agg(ep_rows, "AUROC")[1],
        "AUPRC": _agg(ep_rows, "AUPRC")[0],
        "AUPRC_std": _agg(ep_rows, "AUPRC")[1],
        "MCC": _agg(ep_rows, "MCC")[0],
        "F1": _agg(ep_rows, "F1")[0],
        "Precision": _agg(ep_rows, "Precision")[0],
        "Recall": _agg(ep_rows, "Recall")[0],
        "Specificity": _agg(ep_rows, "Specificity")[0],
        "Top10_Prec": _agg(ep_rows, "Top10_Prec")[0],
        "Top20_Recall": _agg(ep_rows, "Top20_Recall")[0],
        # Surface-only (RSA >= 0.05) Per-Complex Macro Epitope metrics
        "Surf_AUROC": _agg(surf_rows, "AUROC")[0],
        "Surf_AUPRC": _agg(surf_rows, "AUPRC")[0],
        "Surf_MCC": _agg(surf_rows, "MCC")[0],
        "Surf_F1": _agg(surf_rows, "F1")[0],
        # Per-Complex Macro Paratope metrics
        "Pa_AUROC": _agg(pa_rows, "AUROC")[0],
        "Pa_AUPRC": _agg(pa_rows, "AUPRC")[0],
        "Pa_MCC": _agg(pa_rows, "MCC")[0],
        "Pa_F1": _agg(pa_rows, "F1")[0],
        # Per-Complex Macro Pairwise Contact Map metrics
        "CMap_AUROC": float(np.nanmean([it.get("cmap_auroc", np.nan) for it in preds])) if any(np.isfinite(it.get("cmap_auroc", np.nan)) for it in preds) else np.nan,
        "CMap_AUPRC": float(np.nanmean([it.get("cmap_auprc", np.nan) for it in preds])) if any(np.isfinite(it.get("cmap_auprc", np.nan)) for it in preds) else np.nan,
        # Secondary: Micro-pooled Epitope metrics
        "Micro_AUROC": float(roc_auc_score(cat_y, cat_p)) if len(np.unique(cat_y)) >= 2 else np.nan,
        "Micro_AUPRC": float(average_precision_score(cat_y, cat_p)) if len(np.unique(cat_y)) >= 2 else np.nan,
    }
    return summary, per_complex_rows


@torch.no_grad()
def run_antibody_swap_test(
    model,
    jsonl_path: Path,
    h5_path: Path,
    device: torch.device,
    n_decoys: int = 5,
    seed: int = 42,
) -> Optional[dict]:
    """
    Antibody-Specificity Validation (Cognate vs Decoy Antibody Swap Test).
    Keeps each antigen fixed and replaces its cognate antibody with `n_decoys`
    random antibodies from DIFFERENT antibody clusters in the same split.
    A truly antibody-specific model must show a statistically significant drop
    (delta > 0, Wilcoxon p < 0.05) when paired with decoy antibodies.
    """
    ds = ComplexDataset(jsonl_path, h5_path)
    if len(ds) < 6:
        return None
    rng = np.random.default_rng(seed)
    model.eval()

    ab_clusters = [rec.get("ab_cluster", i) for i, rec in enumerate(ds.records)]
    cognate_auroc, decoy_auroc = [], []
    cognate_auprc, decoy_auprc = [], []

    for i in range(len(ds)):
        ag_emb, ab_emb, ag_geom, ag_ca, _, cdr, ep = ds[i][:7]
        y_true = ep.numpy().astype(int)
        if len(np.unique(y_true)) < 2:
            continue

        # Candidate decoys strictly from different antibody clusters
        cand_idxs = [j for j in range(len(ds)) if ab_clusters[j] != ab_clusters[i]]
        if not cand_idxs:
            cand_idxs = [j for j in range(len(ds)) if j != i]
        chosen = rng.choice(cand_idxs, size=min(n_decoys, len(cand_idxs)), replace=False)

        ag_e = ag_emb.unsqueeze(0).to(device)
        ag_g = ag_geom.unsqueeze(0).to(device)
        ag_c = ag_ca.unsqueeze(0).to(device)
        ag_m = torch.ones((1, ag_emb.shape[0]), dtype=torch.bool, device=device)

        # Cognate prediction
        ab_e = ab_emb.unsqueeze(0).to(device)
        cd_t = cdr.unsqueeze(0).to(device)
        ab_m = torch.ones((1, ab_emb.shape[0]), dtype=torch.bool, device=device)
        ep_log, _, _ = model(ag_e, ab_e, cd_t, ag_m, ab_m, ag_geom=ag_g, ag_ca=ag_c)
        p_cog = torch.sigmoid(ep_log[0]).cpu().numpy()
        c_auc = float(roc_auc_score(y_true, p_cog))
        c_prc = float(average_precision_score(y_true, p_cog))

        # Decoy predictions
        d_aucs, d_prcs = [], []
        for j in chosen:
            d_item = ds[int(j)]
            d_ab_emb, d_cdr = d_item[1], d_item[5]
            d_ab_e = d_ab_emb.unsqueeze(0).to(device)
            d_cd_t = d_cdr.unsqueeze(0).to(device)
            d_ab_m = torch.ones((1, d_ab_emb.shape[0]), dtype=torch.bool, device=device)
            d_log, _, _ = model(ag_e, d_ab_e, d_cd_t, ag_m, d_ab_m, ag_geom=ag_g, ag_ca=ag_c)
            p_dec = torch.sigmoid(d_log[0]).cpu().numpy()
            d_aucs.append(float(roc_auc_score(y_true, p_dec)))
            d_prcs.append(float(average_precision_score(y_true, p_dec)))

        cognate_auroc.append(c_auc)
        decoy_auroc.append(float(np.mean(d_aucs)))
        cognate_auprc.append(c_prc)
        decoy_auprc.append(float(np.mean(d_prcs)))

    if len(cognate_auroc) < 5:
        return None

    diff_auc = np.array(cognate_auroc) - np.array(decoy_auroc)
    diff_prc = np.array(cognate_auprc) - np.array(decoy_auprc)
    try:
        p_auc = float(wilcoxon(cognate_auroc, decoy_auroc, alternative="greater").pvalue) if np.any(diff_auc != 0) else 1.0
    except Exception:
        p_auc = 1.0
    try:
        p_prc = float(wilcoxon(cognate_auprc, decoy_auprc, alternative="greater").pvalue) if np.any(diff_prc != 0) else 1.0
    except Exception:
        p_prc = 1.0

    return {
        "n_complexes": len(cognate_auroc),
        "n_decoys": n_decoys,
        "cognate_AUROC": float(np.mean(cognate_auroc)),
        "decoy_AUROC": float(np.mean(decoy_auroc)),
        "delta_AUROC": float(np.mean(diff_auc)),
        "wilcoxon_p_AUROC": p_auc,
        "cognate_AUPRC": float(np.mean(cognate_auprc)),
        "decoy_AUPRC": float(np.mean(decoy_auprc)),
        "delta_AUPRC": float(np.mean(diff_prc)),
        "wilcoxon_p_AUPRC": p_prc,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", type=Path, default=Path("research_ab_epitope/data/splits"))
    parser.add_argument("--h5_path", type=Path, default=Path("research_ab_epitope/data/embeddings.h5"))
    parser.add_argument("--ckpt", type=Path, default=Path("research_ab_epitope/checkpoints/best_model.pt"))
    parser.add_argument("--out_csv", type=Path, default=Path("research_ab_epitope/results/metrics_summary.csv"))
    parser.add_argument("--per_complex_dir", type=Path, default=Path("research_ab_epitope/results/per_complex"))
    parser.add_argument("--swap_csv", type=Path, default=Path("research_ab_epitope/results/antibody_swap_test.csv"))
    parser.add_argument("--run_name", type=str, default="Full_Model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--no_cross_attn", action="store_true")
    parser.add_argument("--no_3d", action="store_true")
    parser.add_argument("--no_contact_map", action="store_true")
    parser.add_argument("--antigen_only", action="store_true")
    parser.add_argument("--run_swap_test", action="store_true")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    # Auto-read checkpoint metadata if present
    meta_path = Path(f"{args.ckpt}.meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    use_cross = meta.get("use_cross_attention", not args.no_cross_attn)
    use_3d = meta.get("use_3d_features", not args.no_3d)
    use_cmap = meta.get("use_contact_map", not args.no_contact_map)
    ag_only = meta.get("antigen_only", args.antigen_only)
    seed = int(meta.get("seed", args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = ComplexDataset(args.splits_dir / "val.jsonl", args.h5_path)
    ag_dim = meta.get("ag_dim", val_ds[0][0].shape[1])
    ab_dim = meta.get("ab_dim", val_ds[0][1].shape[1])
    geom_dim = meta.get("geom_dim", val_ds[0][2].shape[1])

    model = AntibodyAntigenCoPredictor(
        ag_dim=ag_dim,
        ab_dim=ab_dim,
        geom_dim=geom_dim,
        use_cross_attention=use_cross,
        use_3d_features=use_3d,
        use_contact_map=use_cmap,
        antigen_only=ag_only,
    ).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))

    val_preds = predict_complexes(model, args.splits_dir / "val.jsonl", args.h5_path, device)
    ep_th = args.threshold if args.threshold is not None else find_best_threshold(val_preds, "ep_y", "ep_p")
    pa_th = 0.5 if ag_only else find_best_threshold(val_preds, "pa_y", "pa_p")
    print(f"[{args.run_name} | seed={seed}] Thresholds: ep={ep_th:.2f}, pa={pa_th:.2f}")

    split_names = [
        "val",
        "test_unseen_antigen",
        "test_unseen_antibody",
        "test_both_unseen",
        "test_time_split",
        "test_time_split_novel",
        "test_sarscov2_holdout",
    ]
    rows = []
    all_pc_rows = []
    for name in split_names:
        path = args.splits_dir / f"{name}.jsonl"
        if not path.exists():
            continue
        preds = val_preds if name == "val" else predict_complexes(model, path, args.h5_path, device)
        summary, pc_rows = summarize_split(preds, ep_th, pa_th, args.run_name, name, seed, antigen_only=ag_only)
        if summary is None:
            continue
        rows.append(summary)
        all_pc_rows.extend(pc_rows)
        print(
            f"  [{name:22s}] Ep-AUROC={summary['AUROC']:.4f} | Ep-AUPRC={summary['AUPRC']:.4f} | "
            f"MCC={summary['MCC']:.4f} | Surf-AUPRC={summary['Surf_AUPRC']:.4f} | "
            f"Pa-AUROC={summary['Pa_AUROC']:.4f} | CMap-AUROC={summary['CMap_AUROC']:.4f}"
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if args.append and args.out_csv.exists():
        old_df = pd.read_csv(args.out_csv)
        new_df = pd.concat([old_df, new_df], ignore_index=True)
    new_df.to_csv(args.out_csv, index=False)

    args.per_complex_dir.mkdir(parents=True, exist_ok=True)
    pc_path = args.per_complex_dir / f"{args.run_name}_s{seed}.csv"
    pd.DataFrame(all_pc_rows).to_csv(pc_path, index=False)
    print(f"Saved summary -> {args.out_csv} | per-complex -> {pc_path}")

    if args.run_swap_test and not ag_only:
        swap_rows = []
        for sname in ("test_unseen_antigen", "test_unseen_antibody", "test_both_unseen", "test_sarscov2_holdout"):
            spath = args.splits_dir / f"{sname}.jsonl"
            if not spath.exists():
                continue
            res = run_antibody_swap_test(model, spath, args.h5_path, device, n_decoys=5, seed=seed)
            if res is not None:
                res["run_name"] = args.run_name
                res["seed"] = seed
                res["split"] = sname
                swap_rows.append(res)
                print(
                    f"  [SwapTest {sname:21s}] Cognate AUPRC={res['cognate_AUPRC']:.4f} vs Decoy={res['decoy_AUPRC']:.4f} "
                    f"(delta={res['delta_AUPRC']:+.4f}, p={res['wilcoxon_p_AUPRC']:.2e}) | "
                    f"AUROC delta={res['delta_AUROC']:+.4f} (p={res['wilcoxon_p_AUROC']:.2e})"
                )
        if swap_rows:
            args.swap_csv.parent.mkdir(parents=True, exist_ok=True)
            sdf = pd.DataFrame(swap_rows)
            if args.append and args.swap_csv.exists():
                sdf = pd.concat([pd.read_csv(args.swap_csv), sdf], ignore_index=True)
            sdf.to_csv(args.swap_csv, index=False)


if __name__ == "__main__":
    main()
