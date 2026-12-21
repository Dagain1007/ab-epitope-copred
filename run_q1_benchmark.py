"""
End-to-end Q1 Benchmark Orchestrator for Kaggle GPU.
Stages:
  --phase data  : Install static MMseqs2 (Linux), run 01 (Fv+RSA+pairs), 02 (MMseqs2+holdout), 03 (embeddings)
  --phase train : Run 3-seed training/eval across Full_Model, ablations, Antigen_Only, swap tests,
                  classical 3D baselines (RF/MLP), paired Wilcoxon tests, and OOD SARS-CoV-2 case study.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list, env=None):
    print("\n>>>", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def ensure_mmseqs():
    if shutil.which("mmseqs") is not None:
        print("MMseqs2 already available on PATH.")
        return
    mm_dir = Path("/tmp/mmseqs_bin")
    mm_bin = mm_dir / "mmseqs" / "bin" / "mmseqs"
    if not mm_bin.exists():
        mm_dir.mkdir(parents=True, exist_ok=True)
        tgz = mm_dir / "mmseqs-linux-avx2.tar.gz"
        print("Downloading static MMseqs2 Linux binary...")
        run(["curl", "-sSL", "https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz", "-o", str(tgz)])
        run(["tar", "-xzf", str(tgz), "-C", str(mm_dir)])
    os.environ["PATH"] = f"{mm_bin.parent}:{os.environ.get('PATH', '')}"
    print("MMseqs2 ready at:", shutil.which("mmseqs"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["data", "train", "all"], default="all")
    parser.add_argument("--max_sabdab", type=int, default=3500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    py = sys.executable

    if args.phase in ("data", "all"):
        if sys.platform.startswith("linux"):
            try:
                ensure_mmseqs()
            except Exception as e:
                print(f"MMseqs2 download skipped ({e}); falling back to exact-identity clustering.")
        run([py, "-u", "01_fetch_sabdab_and_parse.py", "--max_sabdab", str(args.max_sabdab)])
        run([py, "-u", "02_cluster_and_split.py", "--ag_seq_id", "0.30", "--ab_seq_id", "0.70"])
        run([
            py, "-u", "03_extract_embeddings.py",
            "--ag_model", "facebook/esm2_t33_650M_UR50D",
            "--ab_model", "ablang",
            "--out_h5", "research_ab_epitope/data/embeddings.h5",
        ])
        run([
            py, "-u", "03_extract_embeddings.py",
            "--ag_model", "facebook/esm2_t33_650M_UR50D",
            "--ab_model", "facebook/esm2_t12_35M_UR50D",
            "--out_h5", "research_ab_epitope/data/embeddings_esm_ab.h5",
        ])

    if args.phase in ("train", "all"):
        results_dir = Path("research_ab_epitope/results")
        for f in [results_dir / "metrics_summary.csv", results_dir / "antibody_swap_test.csv"]:
            if f.exists():
                f.unlink()
        pc_dir = results_dir / "per_complex"
        if pc_dir.exists():
            for p in pc_dir.glob("*.csv"):
                p.unlink()

        # Model suite: (name, h5_path, extra_train_flags, run_swap_test)
        # Uses ESM2-650M (Ag) + ESM2-35M (Ab Fv) as primary backbone based on audit,
        # plus AbLang-Fv comparison and controlled ablations (Contrastive, ContactMap, CrossAttn, 3D, Antigen-Only).
        configs = [
            ("Full_Model", "research_ab_epitope/data/embeddings_esm_ab.h5", [], True),
            ("Full_Contrastive", "research_ab_epitope/data/embeddings_esm_ab.h5", ["--lambda_contrast", "0.05"], True),
            ("AbLang_Backbone", "research_ab_epitope/data/embeddings.h5", [], True),
            ("No_ContactMap", "research_ab_epitope/data/embeddings_esm_ab.h5", ["--no_contact_map"], False),
            ("No_CrossAttn", "research_ab_epitope/data/embeddings_esm_ab.h5", ["--no_cross_attn"], False),
            ("No_3D", "research_ab_epitope/data/embeddings_esm_ab.h5", ["--no_3d"], False),
            ("Antigen_Only", "research_ab_epitope/data/embeddings_esm_ab.h5", ["--antigen_only"], False),
        ]

        first_eval = True
        first_swap = True
        for name, h5, extra_flags, do_swap in configs:
            for seed in args.seeds:
                ckpt_name = f"best_{name.lower()}_s{seed}.pt"
                ckpt_path = f"research_ab_epitope/checkpoints/{ckpt_name}"
                run([
                    py, "-u", "04_train.py",
                    "--h5_path", h5,
                    "--ckpt_name", ckpt_name,
                    "--epochs", str(args.epochs),
                    "--batch_size", str(args.batch_size),
                    "--patience", str(args.patience),
                    "--seed", str(seed),
                    *extra_flags,
                ])
                eval_cmd = [
                    py, "-u", "05_evaluate_and_ablate.py",
                    "--h5_path", h5,
                    "--ckpt", ckpt_path,
                    "--run_name", name,
                    "--seed", str(seed),
                ]
                if not first_eval:
                    eval_cmd.append("--append")
                if do_swap:
                    eval_cmd.append("--run_swap_test")
                    if not first_swap and "--append" not in eval_cmd:
                        eval_cmd.append("--append")
                    first_swap = False
                run(eval_cmd)
                first_eval = False

        # Classical 3D Surface ML baselines + Multi-seed tables + Wilcoxon tests + 300 DPI figures
        run([py, "-u", "07_baselines_and_plots.py", "--seed", str(args.seeds[0]), "--ref_model", "Full_Model"])

        # Strict OOD SARS-CoV-2 case study (using seed 42 Full_Model with ESM2-Ab backbone)
        run([
            py, "-u", "06_case_study_sarscov2.py",
            "--h5_path", "research_ab_epitope/data/embeddings_esm_ab.h5",
            "--ckpt", f"research_ab_epitope/checkpoints/best_full_model_s{args.seeds[0]}.pt",
        ])


if __name__ == "__main__":
    main()
