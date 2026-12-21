"""
Phase 4b: Out-of-Distribution Case Study on SARS-CoV-2 Neutralizing Antibodies.
Strictly evaluates on `test_sarscov2_holdout.jsonl` (0% seen during training) to
demonstrate true zero-shot antibody-specific epitope discrimination across distinct
binding sites on SARS-CoV-2 Spike RBD, plus pairwise CDR-Epitope contact heatmaps.
"""

import argparse
import json
from pathlib import Path
from typing import List

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from model import AntibodyAntigenCoPredictor


def _select_diverse_antibodies(records: List[dict], max_ab: int = 6) -> List[dict]:
    """
    Pick neutralizing antibodies targeting the most distinct epitopes (lowest pairwise
    Jaccard overlap of ground-truth epitopes) on the most common antigen length (RBD).
    """
    # Prefer local named SARS-CoV-2 antibodies with RBD-length antigens (150-300 aa)
    named = [r for r in records if r.get("antibody_name") and 140 <= len(r["ag_seq"]) <= 350]
    pool = named if len(named) >= 3 else [r for r in records if len(r["ag_seq"]) <= 400]
    if not pool:
        pool = records
    if len(pool) <= max_ab:
        return pool

    ep_sets = [set(np.where(np.array(r["epitope_labels"]) == 1)[0].tolist()) for r in pool]
    selected = [0]
    while len(selected) < max_ab:
        best_idx, best_max_sim = -1, 2.0
        for i in range(len(pool)):
            if i in selected:
                continue
            max_sim = max(
                len(ep_sets[i] & ep_sets[j]) / max(1, len(ep_sets[i] | ep_sets[j]))
                for j in selected
            )
            if max_sim < best_max_sim:
                best_max_sim = max_sim
                best_idx = i
        if best_idx == -1:
            break
        selected.append(best_idx)
    return [pool[i] for i in selected]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", type=Path, default=Path("research_ab_epitope/data/splits/test_sarscov2_holdout.jsonl"))
    parser.add_argument("--train_jsonl", type=Path, default=Path("research_ab_epitope/data/splits/train.jsonl"))
    parser.add_argument("--h5_path", type=Path, default=Path("research_ab_epitope/data/embeddings.h5"))
    parser.add_argument("--ckpt", type=Path, default=Path("research_ab_epitope/checkpoints/best_full.pt"))
    parser.add_argument("--out_png", type=Path, default=Path("research_ab_epitope/results/sarscov2_case_study.png"))
    parser.add_argument("--out_heatmap", type=Path, default=Path("research_ab_epitope/results/sarscov2_contact_heatmap.png"))
    parser.add_argument("--out_json", type=Path, default=Path("research_ab_epitope/results/sarscov2_case_study_metrics.json"))
    parser.add_argument("--max_ab", type=int, default=6)
    args = parser.parse_args()

    if not args.holdout.exists():
        print(f"Holdout file not found: {args.holdout}")
        return

    with open(args.holdout, "r", encoding="utf-8") as f:
        holdout_recs = [json.loads(line) for line in f if line.strip()]
    if not holdout_recs:
        print("No complexes in test_sarscov2_holdout.jsonl.")
        return

    # Verify zero leakage against train.jsonl
    if args.train_jsonl.exists():
        with open(args.train_jsonl, "r", encoding="utf-8") as f:
            train_pdbs = {json.loads(line).get("pdb_id") for line in f if line.strip()}
        overlap = {r.get("pdb_id") for r in holdout_recs} & train_pdbs
        assert len(overlap) == 0, f"Leakage detected between train and SARS-CoV-2 holdout: {overlap}"

    sars_recs = _select_diverse_antibodies(holdout_recs, max_ab=args.max_ab)
    meta_path = Path(f"{args.ckpt}.meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with h5py.File(args.h5_path, "r") as hf:
        first_grp = hf[sars_recs[0]["complex_id"]]
        ag_dim = meta.get("ag_dim", first_grp["ag_emb"].shape[1])
        ab_dim = meta.get("ab_dim", first_grp["ab_emb"].shape[1])
        geom_dim = meta.get("geom_dim", first_grp["ag_geom"].shape[1] if "ag_geom" in first_grp else 10)

        model = AntibodyAntigenCoPredictor(
            ag_dim=ag_dim,
            ab_dim=ab_dim,
            geom_dim=geom_dim,
            use_cross_attention=meta.get("use_cross_attention", True),
            use_3d_features=meta.get("use_3d_features", True),
            use_contact_map=meta.get("use_contact_map", True),
            antigen_only=meta.get("antigen_only", False),
        ).to(device)
        model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
        model.eval()

        fig, axes = plt.subplots(len(sars_recs), 1, figsize=(12, 2.4 * len(sars_recs)), sharex=False)
        if len(sars_recs) == 1:
            axes = [axes]

        case_metrics = []
        best_contact_vis = None

        for ax, rec in zip(axes, sars_recs):
            grp = hf[rec["complex_id"]]
            ag_emb = torch.from_numpy(grp["ag_emb"][:].astype(np.float32)).unsqueeze(0).to(device)
            ab_emb = torch.from_numpy(grp["ab_emb"][:].astype(np.float32)).unsqueeze(0).to(device)
            ag_geom = torch.from_numpy(grp["ag_geom"][:].astype(np.float32)).unsqueeze(0).to(device)
            ag_ca = torch.from_numpy(grp["ag_ca"][:].astype(np.float32)).unsqueeze(0).to(device)
            cdr = torch.tensor(rec["cdr_mask"], dtype=torch.long).unsqueeze(0).to(device)
            ag_mask = torch.ones((1, ag_emb.shape[1]), dtype=torch.bool, device=device)
            ab_mask = torch.ones((1, ab_emb.shape[1]), dtype=torch.bool, device=device)

            ep_logits, pa_logits, c_logits = model(ag_emb, ab_emb, cdr, ag_mask, ab_mask, ag_geom=ag_geom, ag_ca=ag_ca)
            probs = torch.sigmoid(ep_logits[0]).cpu().numpy()
            pa_probs = torch.sigmoid(pa_logits[0]).cpu().numpy()
            true_ep = np.array(rec["epitope_labels"], dtype=int)
            true_pa = np.array(rec["paratope_labels"], dtype=int)

            ep_auc = float(roc_auc_score(true_ep, probs)) if len(np.unique(true_ep)) >= 2 else np.nan
            ep_prc = float(average_precision_score(true_ep, probs)) if len(np.unique(true_ep)) >= 2 else np.nan
            pa_auc = float(roc_auc_score(true_pa, pa_probs)) if len(np.unique(true_pa)) >= 2 else np.nan
            pa_prc = float(average_precision_score(true_pa, pa_probs)) if len(np.unique(true_pa)) >= 2 else np.nan

            label_name = rec.get("antibody_name", rec["complex_id"])
            case_metrics.append({
                "complex_id": rec["complex_id"],
                "pdb_id": rec.get("pdb_id", ""),
                "antibody_name": label_name,
                "ag_len": len(true_ep),
                "ep_auroc": ep_auc,
                "ep_auprc": ep_prc,
                "pa_auroc": pa_auc,
                "pa_auprc": pa_prc,
            })

            ax.plot(probs, label="Predicted Epitope Prob", color="#1f77b4", lw=1.4)
            pos_idx = np.where(true_ep == 1)[0]
            ax.scatter(pos_idx, np.ones_like(pos_idx) * 1.03, color="#d62728", s=18, zorder=5, label="True Epitope (<=4.5 A)")
            ax.set_ylim(-0.05, 1.16)
            ax.set_ylabel("Prob", fontsize=9)
            ax.set_title(
                f"OOD Zero-Shot: {label_name} ({rec['complex_id']}) | "
                f"Ep-AUROC={ep_auc:.3f}, Ep-AUPRC={ep_prc:.3f} | Pa-AUROC={pa_auc:.3f}",
                fontsize=10,
                fontweight="bold",
            )
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(alpha=0.25, linestyle="--")

            if c_logits is not None and (best_contact_vis is None or ep_prc > best_contact_vis["ep_prc"]):
                best_contact_vis = {
                    "ep_prc": ep_prc,
                    "title": f"{label_name} ({rec['complex_id']})",
                    "cmap_prob": torch.sigmoid(c_logits[0]).cpu().numpy(),
                    "pairs": rec.get("contact_pairs", []),
                    "cdr_mask": rec["cdr_mask"],
                }

        axes[-1].set_xlabel("Antigen Residue Index", fontsize=10)
        plt.tight_layout()
        args.out_png.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.out_png, dpi=300)
        plt.close(fig)
        print(f"Saved OOD SARS-CoV-2 case study plot -> {args.out_png}")

        # Plot pairwise Contact Map heatmap for the top example
        if best_contact_vis is not None:
            cprob = best_contact_vis["cmap_prob"]
            pairs = best_contact_vis["pairs"]
            cdr_arr = np.array(best_contact_vis["cdr_mask"])
            fig2, ax2 = plt.subplots(figsize=(10, 5.5))
            im = ax2.imshow(cprob, aspect="auto", cmap="viridis", origin="lower")
            plt.colorbar(im, ax=ax2, label="Predicted Contact Probability")
            if pairs:
                ys = [p[0] for p in pairs]
                xs = [p[1] for p in pairs]
                ax2.scatter(xs, ys, facecolors="none", edgecolors="#ff4444", s=28, lw=1.2, label="True Heavy-Atom Contacts (<=4.5 A)")
            for cdr_id, col in [(1, "#ffd700"), (2, "#00e5ff"), (3, "#ff6ec7")]:
                idxs = np.where(cdr_arr == cdr_id)[0]
                if len(idxs) > 0:
                    ax2.axvspan(idxs[0], idxs[-1], color=col, alpha=0.12, label=f"CDR{cdr_id}")
            ax2.set_xlabel("Antibody Fv Residue Index (VH + VL)")
            ax2.set_ylabel("Antigen Residue Index")
            ax2.set_title(f"Predicted Pairwise Epitope-Paratope Contact Map: {best_contact_vis['title']}")
            ax2.legend(loc="upper right", fontsize=8)
            plt.tight_layout()
            plt.savefig(args.out_heatmap, dpi=300)
            plt.close(fig2)
            print(f"Saved pairwise contact heatmap -> {args.out_heatmap}")

        args.out_json.write_text(json.dumps(case_metrics, indent=2), encoding="utf-8")
        print(f"Saved case study metrics -> {args.out_json}")


if __name__ == "__main__":
    main()
