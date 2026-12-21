"""
Phase 4c: Classical 3D Surface ML Baselines (RandomForest & MLP ported from
run_conformational_bcell_baseline.py), Multi-Seed Paper Table Aggregation,
Paired Wilcoxon Signed-Rank Significance Tests, and Publication Figures (300 DPI).
"""

import argparse
import json
import re
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

eval_mod = import_module("05_evaluate_and_ablate")
find_best_threshold = eval_mod.find_best_threshold
summarize_split = eval_mod.summarize_split

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
AA_PHYS = {
    "A": [1.8, 0.0, 0.0], "C": [2.5, 0.0, 1.48], "D": [-3.5, -1.0, 49.7],
    "E": [-3.5, -1.0, 49.9], "F": [2.8, 0.0, 0.35], "G": [-0.4, 0.0, 0.0],
    "H": [-3.2, 0.1, 51.6], "I": [4.5, 0.0, 0.13], "K": [-3.9, 1.0, 49.5],
    "L": [3.8, 0.0, 0.13], "M": [1.9, 0.0, 1.43], "N": [-3.5, 0.0, 3.38],
    "P": [-1.6, 0.0, 1.58], "Q": [-3.5, 0.0, 3.53], "R": [-4.5, 1.0, 52.0],
    "S": [-0.8, 0.0, 1.67], "T": [-0.7, 0.0, 1.66], "V": [4.2, 0.0, 0.13],
    "W": [-0.9, 0.0, 2.1], "Y": [-1.3, 0.0, 1.61],
}


def build_classical_3d_features(rec: dict, hf: h5py.File) -> np.ndarray:
    """33D antigen residue features: 20 AA one-hot + 3 physicochemical + 10D 3D surface/RSA/CB."""
    seq = rec["ag_seq"]
    n = len(seq)
    aa_oh = np.zeros((n, 20), dtype=np.float32)
    aa_ph = np.zeros((n, 3), dtype=np.float32)
    for i, aa in enumerate(seq):
        if aa in AA_TO_IDX:
            aa_oh[i, AA_TO_IDX[aa]] = 1.0
            aa_ph[i] = AA_PHYS[aa]
    geom = hf[rec["complex_id"]]["ag_geom"][:].astype(np.float32)
    return np.hstack([aa_oh, aa_ph, geom[:n]])


def run_classical_baselines(splits_dir: Path, h5_path: Path, out_csv: Path, per_complex_dir: Path, seed: int = 42):
    """Train RandomForest_3D and MLP_3D on train.jsonl and evaluate across all splits."""
    with open(splits_dir / "train.jsonl", "r", encoding="utf-8") as f:
        train_recs = [json.loads(line) for line in f if line.strip()]

    with h5py.File(h5_path, "r") as hf:
        X_list, y_list = [], []
        for rec in train_recs:
            X_list.append(build_classical_3d_features(rec, hf))
            y_list.append(np.asarray(rec["epitope_labels"], dtype=np.int32))
        X_tr = np.vstack(X_list)
        y_tr = np.concatenate(y_list)

        # Balanced subsampling for fast classical training (keep all positives + 5x negatives)
        rng = np.random.default_rng(seed)
        pos_idx = np.where(y_tr == 1)[0]
        neg_idx = np.where(y_tr == 0)[0]
        max_neg = min(len(neg_idx), max(len(pos_idx) * 5, 60000))
        sub_neg = rng.choice(neg_idx, size=max_neg, replace=False)
        keep = np.concatenate([pos_idx, sub_neg])
        rng.shuffle(keep)
        X_sub, y_sub = X_tr[keep], y_tr[keep]

        scaler = StandardScaler()
        X_sub_s = scaler.fit_transform(X_sub)

        models = {
            "RandomForest_3D": RandomForestClassifier(
                n_estimators=200, max_depth=14, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=seed
            ),
            "MLP_3D": MLPClassifier(
                hidden_layer_sizes=(128, 64), max_iter=150, early_stopping=True, random_state=seed
            ),
        }

        split_names = [
            "val",
            "test_unseen_antigen",
            "test_unseen_antibody",
            "test_both_unseen",
            "test_time_split",
            "test_time_split_novel",
            "test_sarscov2_holdout",
        ]
        loaded_splits: Dict[str, List[dict]] = {}
        for name in split_names:
            p = splits_dir / f"{name}.jsonl"
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    loaded_splits[name] = [json.loads(line) for line in f if line.strip()]

        summary_rows = []
        per_complex_dir.mkdir(parents=True, exist_ok=True)

        for mname, clf in models.items():
            print(f"Training classical 3D baseline: {mname} on {len(y_sub)} residues...")
            clf.fit(X_sub_s, y_sub)

            def _pred_recs(recs: List[dict]) -> List[dict]:
                out = []
                for rec in recs:
                    X_r = scaler.transform(build_classical_3d_features(rec, hf))
                    probs = clf.predict_proba(X_r)[:, 1]
                    grp = hf[rec["complex_id"]]
                    rsa = grp["ag_rsa"][:].astype(np.float32) if "ag_rsa" in grp else np.ones(len(probs))
                    out.append({
                        "complex_id": rec["complex_id"],
                        "ep_y": np.asarray(rec["epitope_labels"], dtype=int),
                        "ep_p": probs,
                        "ag_rsa": rsa,
                        "pa_y": np.asarray(rec["paratope_labels"], dtype=int),
                        "pa_p": np.zeros(len(rec["paratope_labels"]), dtype=np.float32),
                    })
                return out

            val_preds = _pred_recs(loaded_splits.get("val", []))
            ep_th = find_best_threshold(val_preds, "ep_y", "ep_p")
            pc_all = []
            for sname, recs in loaded_splits.items():
                if not recs:
                    continue
                preds = val_preds if sname == "val" else _pred_recs(recs)
                summ, pc_rows = summarize_split(preds, ep_th, 0.5, mname, sname, seed, antigen_only=True)
                if summ is not None:
                    summary_rows.append(summ)
                    pc_all.extend(pc_rows)
                    print(f"  [{mname} | {sname:22s}] Ep-AUROC={summ['AUROC']:.4f} | Ep-AUPRC={summ['AUPRC']:.4f} | MCC={summ['MCC']:.4f}")
            pd.DataFrame(pc_all).to_csv(per_complex_dir / f"{mname}_s{seed}.csv", index=False)

    if summary_rows:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        new_df = pd.DataFrame(summary_rows)
        if out_csv.exists():
            old_df = pd.read_csv(out_csv)
            # Remove previous rows of classical baselines to avoid duplicates
            old_df = old_df[~old_df["run_name"].isin(["RandomForest_3D", "MLP_3D"])]
            new_df = pd.concat([old_df, new_df], ignore_index=True)
        new_df.to_csv(out_csv, index=False)
        print(f"Appended classical 3D baselines -> {out_csv}")


def _base_model_name(run_name: str) -> str:
    return re.sub(r"_s\d+$", "", str(run_name))


def aggregate_and_test(results_dir: Path, reference_model: str = "Full_Model"):
    """Aggregate multi-seed results (mean +/- std), run paired Wilcoxon tests, and render figures."""
    metrics_csv = results_dir / "metrics_summary.csv"
    pc_dir = results_dir / "per_complex"
    swap_csv = results_dir / "antibody_swap_test.csv"

    if not metrics_csv.exists():
        print(f"Missing {metrics_csv}")
        return

    df = pd.read_csv(metrics_csv)
    df["model"] = df["run_name"].map(_base_model_name)

    key_cols = ["AUROC", "AUPRC", "MCC", "F1", "Surf_AUROC", "Surf_AUPRC", "Top10_Prec", "Pa_AUROC", "Pa_AUPRC", "CMap_AUROC", "CMap_AUPRC"]
    agg_rows = []
    for (model, split), g in df.groupby(["model", "split"], sort=False):
        row = {"model": model, "split": split, "n_seeds": len(g), "n_complexes": int(g["n_complexes"].iloc[0])}
        for c in key_cols:
            if c in g.columns:
                vals = g[c].dropna()
                row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
                row[f"{c}_std"] = float(vals.std(ddof=0)) if len(vals) > 1 else 0.0
        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(results_dir / "paper_table_main.csv", index=False)
    print(f"Saved multi-seed publication table -> {results_dir / 'paper_table_main.csv'}")

    # Paired Wilcoxon signed-rank tests across per-complex scores (averaged across seeds per complex)
    if pc_dir.exists():
        pc_files = sorted(pc_dir.glob("*.csv"))
        if pc_files:
            pc_df = pd.concat([pd.read_csv(p) for p in pc_files], ignore_index=True)
            pc_df["model"] = pc_df["run_name"].map(_base_model_name)
            pc_mean = (
                pc_df.groupby(["model", "split", "complex_id"], as_index=False)[["ep_auroc", "ep_auprc", "surf_auprc"]]
                .mean()
            )
            w_rows = []
            ref_df = pc_mean[pc_mean["model"] == reference_model]
            for split in sorted(pc_mean["split"].unique()):
                r_s = ref_df[ref_df["split"] == split].set_index("complex_id")
                if len(r_s) < 5:
                    continue
                for mod in sorted(pc_mean["model"].unique()):
                    if mod == reference_model:
                        continue
                    m_s = pc_mean[(pc_mean["model"] == mod) & (pc_mean["split"] == split)].set_index("complex_id")
                    common = r_s.index.intersection(m_s.index)
                    if len(common) < 5:
                        continue
                    row = {"reference": reference_model, "comparator": mod, "split": split, "n_common": len(common)}
                    for metric in ("ep_auroc", "ep_auprc"):
                        a = r_s.loc[common, metric].values
                        b = m_s.loc[common, metric].values
                        diff = a - b
                        try:
                            pval = float(wilcoxon(a, b, alternative="two-sided").pvalue) if np.any(diff != 0) else 1.0
                        except Exception:
                            pval = 1.0
                        row[f"delta_{metric}"] = float(np.mean(diff))
                        row[f"p_{metric}"] = pval
                    w_rows.append(row)
            if w_rows:
                w_df = pd.DataFrame(w_rows)
                w_df.to_csv(results_dir / "wilcoxon_pvalues.csv", index=False)
                print(f"Saved paired Wilcoxon significance tests -> {results_dir / 'wilcoxon_pvalues.csv'}")

    # Figure 1: Main benchmark & ablation comparison across key test splits
    target_splits = ["test_unseen_antigen", "test_unseen_antibody", "test_both_unseen", "test_time_split_novel", "test_sarscov2_holdout"]
    plot_splits = [s for s in target_splits if s in agg_df["split"].unique()]
    if plot_splits:
        models_order = [m for m in agg_df["model"].unique()]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        x = np.arange(len(plot_splits))
        width = 0.8 / max(1, len(models_order))

        for ax, metric, title in zip(axes, ["AUROC", "AUPRC"], ["Per-Complex Epitope AUROC", "Per-Complex Epitope AUPRC"]):
            for idx, m in enumerate(models_order):
                sub = agg_df[agg_df["model"] == m].set_index("split")
                means = [sub.loc[s, f"{metric}_mean"] if s in sub.index else 0.0 for s in plot_splits]
                stds = [sub.loc[s, f"{metric}_std"] if s in sub.index else 0.0 for s in plot_splits]
                ax.bar(x + idx * width, means, width, yerr=stds, capsize=2, label=m)
            ax.set_xticks(x + width * (len(models_order) - 1) / 2)
            ax.set_xticklabels([s.replace("test_", "") for s in plot_splits], rotation=18, ha="right", fontsize=9)
            ax.set_ylabel(metric)
            ax.set_title(title, fontweight="bold")
            ax.grid(axis="y", alpha=0.25, linestyle="--")
            ax.legend(fontsize=7.5, ncol=2)

        plt.tight_layout()
        plt.savefig(results_dir / "fig_ablation_comparison.png", dpi=300)
        plt.close(fig)
        print(f"Saved ablation comparison figure -> {results_dir / 'fig_ablation_comparison.png'}")

    # Figure 2: Antibody-Swap Specificity Test
    if swap_csv.exists():
        sdf = pd.read_csv(swap_csv)
        sdf["model"] = sdf["run_name"].map(_base_model_name)
        s_agg = sdf.groupby(["model", "split"], as_index=False)[["cognate_AUPRC", "decoy_AUPRC", "delta_AUPRC", "wilcoxon_p_AUPRC"]].mean()
        s_agg.to_csv(results_dir / "paper_table_swap_test.csv", index=False)

        ref_swap = s_agg[s_agg["model"] == reference_model]
        if len(ref_swap) > 0:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            xs = np.arange(len(ref_swap))
            ax.bar(xs - 0.18, ref_swap["cognate_AUPRC"], 0.35, label="Cognate Antibody", color="#1f77b4")
            ax.bar(xs + 0.18, ref_swap["decoy_AUPRC"], 0.35, label="Decoy Antibody (5x avg)", color="#ff7f0e")
            for i, row in enumerate(ref_swap.itertuples()):
                top = max(row.cognate_AUPRC, row.decoy_AUPRC) + 0.01
                ax.text(i, top, f"Δ={row.delta_AUPRC:+.3f}\np={row.wilcoxon_p_AUPRC:.1e}", ha="center", fontsize=8.5)
            ax.set_xticks(xs)
            ax.set_xticklabels([s.replace("test_", "") for s in ref_swap["split"]], fontsize=9)
            ax.set_ylabel("Per-Complex Epitope AUPRC")
            ax.set_title(f"Antibody-Specificity Swap Test ({reference_model})", fontweight="bold")
            ax.set_ylim(0, max(ref_swap["cognate_AUPRC"].max(), ref_swap["decoy_AUPRC"].max()) * 1.25)
            ax.legend()
            ax.grid(axis="y", alpha=0.25, linestyle="--")
            plt.tight_layout()
            plt.savefig(results_dir / "fig_antibody_swap.png", dpi=300)
            plt.close(fig)
            print(f"Saved antibody swap figure -> {results_dir / 'fig_antibody_swap.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", type=Path, default=Path("research_ab_epitope/data/splits"))
    parser.add_argument("--h5_path", type=Path, default=Path("research_ab_epitope/data/embeddings.h5"))
    parser.add_argument("--results_dir", type=Path, default=Path("research_ab_epitope/results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_classical", action="store_true")
    parser.add_argument("--ref_model", type=str, default="Full_Model")
    args = parser.parse_args()

    if not args.skip_classical:
        run_classical_baselines(
            args.splits_dir,
            args.h5_path,
            args.results_dir / "metrics_summary.csv",
            args.results_dir / "per_complex",
            seed=args.seed,
        )
    aggregate_and_test(args.results_dir, reference_model=args.ref_model)


if __name__ == "__main__":
    main()
