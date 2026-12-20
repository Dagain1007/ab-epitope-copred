"""
Phase 4b: Case study on SARS-CoV-2 neutralizing antibodies (from List_nAbs_SARS-CoV-2.csv).
Demonstrates antibody-specific epitope heatmaps on the same Spike RBD antigen.
"""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import AntibodyAntigenCoPredictor


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complexes", type=Path, default=Path("research_ab_epitope/data/complexes.jsonl"))
    parser.add_argument("--h5_path", type=Path, default=Path("research_ab_epitope/data/embeddings.h5"))
    parser.add_argument("--ckpt", type=Path, default=Path("research_ab_epitope/checkpoints/best_model.pt"))
    parser.add_argument("--out_png", type=Path, default=Path("research_ab_epitope/results/sarscov2_case_study.png"))
    parser.add_argument("--max_ab", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.complexes, "r", encoding="utf-8") as f:
        sars_recs = [
            json.loads(line) for line in f
            if line.strip() and '"sarscov2_' in line
        ][:args.max_ab]

    if not sars_recs:
        print("No SARS-CoV-2 complexes found in complexes.jsonl.")
        return

    with h5py.File(args.h5_path, "r") as hf:
        first_grp = hf[sars_recs[0]["complex_id"]]
        ag_dim = first_grp["ag_emb"].shape[1]
        ab_dim = first_grp["ab_emb"].shape[1]

        model = AntibodyAntigenCoPredictor(ag_dim=ag_dim, ab_dim=ab_dim).to(device)
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        model.eval()

        fig, axes = plt.subplots(len(sars_recs), 1, figsize=(12, 2.2 * len(sars_recs)), sharex=False)
        if len(sars_recs) == 1:
            axes = [axes]

        for ax, rec in zip(axes, sars_recs):
            grp = hf[rec["complex_id"]]
            ag_emb = torch.from_numpy(grp["ag_emb"][:].astype(np.float32)).unsqueeze(0).to(device)
            ab_emb = torch.from_numpy(grp["ab_emb"][:].astype(np.float32)).unsqueeze(0).to(device)
            ag_geom = torch.from_numpy(grp["ag_geom"][:].astype(np.float32)).unsqueeze(0).to(device) if "ag_geom" in grp else torch.zeros(1, ag_emb.shape[1], 8, device=device)
            ag_ca = torch.from_numpy(grp["ag_ca"][:].astype(np.float32)).unsqueeze(0).to(device) if "ag_ca" in grp else torch.zeros(1, ag_emb.shape[1], 3, device=device)
            cdr = torch.tensor(rec["cdr_mask"], dtype=torch.long).unsqueeze(0).to(device)
            ag_mask = torch.ones((1, ag_emb.shape[1]), dtype=torch.bool, device=device)
            ab_mask = torch.ones((1, ab_emb.shape[1]), dtype=torch.bool, device=device)

            ep_logits, _ = model(ag_emb, ab_emb, cdr, ag_mask, ab_mask, ag_geom=ag_geom, ag_ca=ag_ca)
            probs = torch.sigmoid(ep_logits[0]).cpu().numpy()
            true_ep = np.array(rec["epitope_labels"])

            ax.plot(probs, label="Predicted Prob", color="#1f77b4", lw=1.2)
            pos_idx = np.where(true_ep == 1)[0]
            ax.scatter(pos_idx, np.ones_like(pos_idx) * 1.02, color="#d62728", s=12, label="True Epitope (<=4.5A)")
            ax.set_ylim(-0.05, 1.15)
            ax.set_title(f"{rec.get('antibody_name', rec['complex_id'])} ({rec['complex_id']})", fontsize=10)
            ax.legend(loc="upper right", fontsize=8)

        plt.tight_layout()
        args.out_png.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.out_png, dpi=150)
        print(f"Saved SARS-CoV-2 multi-antibody case study plot to {args.out_png}")


if __name__ == "__main__":
    main()
