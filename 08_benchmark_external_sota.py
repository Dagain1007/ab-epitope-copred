"""
Phase 4d (External SOTA Benchmark): Head-to-head evaluation of published
state-of-the-art conformational/B-cell epitope predictors on the exact
MMseqs2 zero-leakage test splits:
  - BepiPred-3.0 (Clifford et al., Protein Science 2022) [ESM-2 650M + BP3 ensemble]
  - DiscoTope-3.0 (Hoie et al., Frontiers in Immunology 2024) [ESM-IF1 + RSA + XGBoost ensemble]

Outputs:
  - research_ab_epitope/results/per_complex/BepiPred3_s42.csv
  - research_ab_epitope/results/per_complex/DiscoTope3_s42.csv
  - research_ab_epitope/results/sota_external_summary.csv
  - research_ab_epitope/results/sota_wilcoxon_pvalues.csv
"""

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}

EVAL_SPLITS = [
    "val",
    "test_unseen_antigen",
    "test_unseen_antibody",
    "test_both_unseen",
    "test_time_split",
    "test_time_split_novel",
    "test_sarscov2_holdout",
]


def load_eval_splits(lite_path: Path) -> Dict[str, List[dict]]:
    if lite_path.exists():
        with gzip.open(lite_path, "rt", encoding="utf-8") as f:
            return json.load(f)
    raise FileNotFoundError(f"Missing eval splits bundle: {lite_path}")


def _extract_chain_atom_lines(pdb_text: str, target_chain: str) -> Tuple[List[str], str]:
    """
    Extract clean ATOM lines for one antigen chain matching 01_fetch_sabdab_and_parse.py
    residue filtering, setting B-factor = 100.00 (solved-structure convention for DiscoTope-3.0).
    """
    lines_out: List[str] = []
    seen_res: Dict[Tuple[str, str], str] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        if line[21] != target_chain:
            continue
        alt_loc = line[16]
        if alt_loc not in (" ", "A"):
            continue
        res_name = line[17:20].strip()
        if res_name not in AA3_TO_1:
            continue
        atom_name = line[12:16].strip()
        element = line[76:78].strip() if len(line) >= 78 else ""
        if element == "H" or atom_name.startswith("H"):
            continue

        res_seq = line[22:26].strip()
        i_code = line[26].strip()
        rkey = (res_seq, i_code)
        if rkey not in seen_res:
            seen_res[rkey] = AA3_TO_1[res_name]

        # Normalize altLoc to space, MSE->MET optional, keep original line with B-factor=100.00
        padded = line.ljust(80)
        fixed = padded[:16] + " " + padded[17:60] + "100.00" + padded[66:80]
        lines_out.append(fixed.rstrip())

    seq = "".join(seen_res.values())
    return lines_out, seq


def _align_chain_scores(
    target_seq: str,
    pred_seq: str,
    pred_scores: np.ndarray,
    fill_val: Optional[float] = None,
) -> np.ndarray:
    """Align DiscoTope-3.0 per-residue scores onto target chain sequence."""
    n = len(target_seq)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if len(pred_scores) == 0:
        return np.zeros(n, dtype=np.float32)
    if pred_seq == target_seq and len(pred_scores) == n:
        return pred_scores.astype(np.float32)

    default_v = float(np.min(pred_scores)) if fill_val is None else float(fill_val)
    out = np.full(n, default_v, dtype=np.float32)
    sm = SequenceMatcher(None, target_seq, pred_seq, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out[i1:i2] = pred_scores[j1:j2]
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            out[i1:i2] = pred_scores[j1:j2]
    return out


def _evaluate_and_save_predictions(
    splits_data: Dict[str, List[dict]],
    complex_preds: Dict[str, np.ndarray],
    model_name: str,
    out_per_complex: Path,
    seed: int = 42,
) -> List[dict]:
    eval_mod = import_module("05_evaluate_and_ablate")
    find_best_threshold = eval_mod.find_best_threshold
    summarize_split = eval_mod.summarize_split

    def _build_preds(recs: List[dict]) -> List[dict]:
        items = []
        for r in recs:
            cid = r["complex_id"]
            if cid not in complex_preds:
                continue
            probs = complex_preds[cid]
            y_ep = np.asarray(r["epitope_labels"], dtype=int)
            if len(probs) != len(y_ep):
                continue
            items.append({
                "complex_id": cid,
                "ep_y": y_ep,
                "ep_p": probs.astype(np.float32),
                "ag_rsa": np.asarray(r["ag_rsa"], dtype=np.float32),
                "pa_y": np.zeros(1, dtype=int),
                "pa_p": np.zeros(1, dtype=np.float32),
            })
        return items

    val_preds = _build_preds(splits_data.get("val", []))
    ep_th = find_best_threshold(val_preds, "ep_y", "ep_p") if val_preds else 0.5
    print(f"[{model_name}] Tuned Val threshold (macro MCC) = {ep_th:.3f} on {len(val_preds)} complexes")

    summary_rows = []
    pc_all = []
    for sname in EVAL_SPLITS:
        recs = splits_data.get(sname, [])
        if not recs:
            continue
        preds = val_preds if sname == "val" else _build_preds(recs)
        summ, pc_rows = summarize_split(preds, ep_th, 0.5, model_name, sname, seed, antigen_only=True)
        if summ is not None:
            summary_rows.append(summ)
            pc_all.extend(pc_rows)
            print(
                f"  [{model_name:14s} | {sname:22s}] n={len(preds):3d} | "
                f"Ep-AUROC={summ['AUROC']:.4f} | Ep-AUPRC={summ['AUPRC']:.4f} | "
                f"Surf-AUPRC={summ['Surf_AUPRC']:.4f} | Top10={summ['Top10_Prec']:.4f}"
            )

    out_per_complex.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pc_all).to_csv(out_per_complex, index=False)
    print(f"Saved per-complex scores to {out_per_complex}")
    return summary_rows


def run_bepipred3(splits_data: Dict[str, List[dict]], out_dir: Path) -> List[dict]:
    """Run official BepiPred-3.0 (ESM-2 650M + 5-fold BP3C50IDSeqLenFFNN ensemble)."""
    import torch
    import torch.nn as nn
    import esm
    from bp3 import bepipred3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running BepiPred-3.0 on device={device}...")

    unique_seqs = sorted({r["ag_seq"] for rows in splits_data.values() for r in rows})
    print(f"Encoding {len(unique_seqs)} unique antigen sequences with fair-esm esm2_t33_650M_UR50D...")

    esm_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    esm_model = esm_model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()

    # Load 5-fold official BepiPred-3.0 ensemble (webserver mode: add_seq_len=True)
    models_path = Path(bepipred3.__file__).resolve().parent / "BP3Models" / "BP3C50IDSeqLenFFNN"
    fold_paths = sorted(models_path.glob("*Fold*"))
    if not fold_paths:
        raise FileNotFoundError(f"Could not find BP3 weights at {models_path}")
    bp3_models = []
    for fp in fold_paths:
        m = bepipred3.MyDenseNetWithSeqLen()
        m.load_state_dict(torch.load(fp, map_location=device))
        m = m.to(device).eval()
        bp3_models.append(m)
    softmax_fn = nn.Softmax(dim=1)
    print(f"Loaded {len(bp3_models)} BepiPred-3.0 fold models from {models_path}.")

    def _encode_seq_esm2(seq: str) -> torch.Tensor:
        # Handle arbitrary length cleanly via overlapping chunks if > 1020 residues
        clean_seq = "".join(aa if aa in "ACDEFGHIKLMNPQRSTVWYX" else "X" for aa in seq.upper())
        L = len(clean_seq)
        max_chunk = 1020
        stride = 900
        if L <= max_chunk:
            _, _, tokens = batch_converter([("ag", clean_seq)])
            tokens = tokens.to(device)
            with torch.no_grad():
                res = esm_model(tokens, repr_layers=[33], return_contacts=False)
            return res["representations"][33][0, 1 : L + 1].float()

        acc = torch.zeros((L, 1280), dtype=torch.float32, device=device)
        cnt = torch.zeros((L, 1), dtype=torch.float32, device=device)
        pos = 0
        while pos < L:
            end = min(L, pos + max_chunk)
            sub = clean_seq[pos:end]
            _, _, tokens = batch_converter([("ag", sub)])
            tokens = tokens.to(device)
            with torch.no_grad():
                res = esm_model(tokens, repr_layers=[33], return_contacts=False)
            emb = res["representations"][33][0, 1 : len(sub) + 1].float()
            acc[pos:end] += emb
            cnt[pos:end] += 1.0
            if end == L:
                break
            pos += stride
        return acc / cnt.clamp(min=1.0)

    seq_to_probs: Dict[str, np.ndarray] = {}
    for idx, seq in enumerate(unique_seqs):
        emb = _encode_seq_esm2(seq)  # [L, 1280]
        seq_len_col = torch.full((emb.shape[0], 1), float(emb.shape[0]), device=device, dtype=torch.float32)
        feat = torch.cat([emb, seq_len_col], dim=1).unsqueeze(0)  # [1, L, 1281]
        fold_probs = []
        with torch.no_grad():
            for m in bp3_models:
                logits = m(feat)  # [L, 2]
                probs = softmax_fn(logits)[:, 1]
                fold_probs.append(probs)
        avg_prob = torch.mean(torch.stack(fold_probs, dim=1), dim=1).cpu().numpy().astype(np.float32)
        seq_to_probs[seq] = avg_prob
        if (idx + 1) % 200 == 0 or (idx + 1) == len(unique_seqs):
            print(f"  BepiPred-3.0 progress: {idx + 1}/{len(unique_seqs)} unique antigens")

    # Free GPU memory before DiscoTope-3.0
    del esm_model, bp3_models
    torch.cuda.empty_cache()

    complex_preds = {
        r["complex_id"]: seq_to_probs[r["ag_seq"]]
        for rows in splits_data.values()
        for r in rows
    }
    return _evaluate_and_save_predictions(
        splits_data,
        complex_preds,
        model_name="BepiPred3",
        out_per_complex=out_dir / "per_complex" / "BepiPred3_s42.csv",
        seed=42,
    )


def _prepare_pdb_sources(splits_data: Dict[str, List[dict]], pdb_cache: Path) -> Dict[str, str]:
    """Load PDB texts from SARS-CoV-2-nAbs.zip, pdb_cache, or RCSB download."""
    pdb_cache.mkdir(parents=True, exist_ok=True)
    needed_pdbs = sorted({r["pdb_id"].lower() for rows in splits_data.values() for r in rows})
    pdb_texts: Dict[str, str] = {}

    zip_path = BASE_DIR / "bcell_conformational_benchmark" / "SARS-CoV-2-nAbs.zip"
    if not zip_path.exists():
        zip_path = BASE_DIR.parent / "bcell_conformational_benchmark" / "SARS-CoV-2-nAbs.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            names_lower = {Path(n).stem.lower(): n for n in zf.namelist() if n.endswith(".pdb")}
            for pid in needed_pdbs:
                if pid in names_lower:
                    pdb_texts[pid] = zf.read(names_lower[pid]).decode("utf-8", errors="ignore")

    missing = []
    for pid in needed_pdbs:
        if pid in pdb_texts:
            continue
        pfile = pdb_cache / f"{pid}.pdb"
        if pfile.exists() and pfile.stat().st_size > 100:
            pdb_texts[pid] = pfile.read_text(encoding="utf-8", errors="ignore")
        else:
            missing.append(pid)

    def _dl(pid: str):
        pfile = pdb_cache / f"{pid}.pdb"
        url = f"https://files.rcsb.org/download/{pid.upper()}.pdb"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                if r.status == 200:
                    txt = r.read().decode("utf-8", errors="ignore")
                    pfile.write_text(txt, encoding="utf-8")
        except Exception:
            pass

    if missing:
        print(f"Downloading {len(missing)} PDB structures from RCSB for DiscoTope-3.0...")
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(_dl, missing))
        for pid in missing:
            pfile = pdb_cache / f"{pid}.pdb"
            if pfile.exists():
                pdb_texts[pid] = pfile.read_text(encoding="utf-8", errors="ignore")

    print(f"Loaded {len(pdb_texts)}/{len(needed_pdbs)} unique PDB structures.")
    return pdb_texts


def run_discotope3(
    splits_data: Dict[str, List[dict]],
    out_dir: Path,
    dt3_repo_dir: Path,
    batch_size: int = 120,
) -> List[dict]:
    """Run official DiscoTope-3.0 (ESM-IF1 + RSA + 100 XGBoost ensemble) over single antigen chains."""
    pdb_cache = BASE_DIR / "data" / "pdb_cache"
    pdb_texts = _prepare_pdb_sources(splits_data, pdb_cache)

    work_root = out_dir / "discotope3_work"
    chain_pdb_dir = work_root / "chains_pdb"
    dt3_out_dir = work_root / "predictions"
    chain_pdb_dir.mkdir(parents=True, exist_ok=True)
    dt3_out_dir.mkdir(parents=True, exist_ok=True)

    # Write clean single-chain PDBs deduplicated over unique (pdb_id, chain)
    chain_seqs: Dict[Tuple[str, str], str] = {}
    unique_chains = sorted({(r["pdb_id"].lower(), ch) for rows in splits_data.values() for r in rows for ch in r["ag_chains"]})
    for pid, ch in unique_chains:
        txt = pdb_texts.get(pid, "")
        if not txt:
            continue
        lines, seq = _extract_chain_atom_lines(txt, ch)
        if not lines or len(seq) < 5:
            continue
        chain_seqs[(pid, ch)] = seq
        stem = f"{pid}__{ch}"
        out_pdb = chain_pdb_dir / f"{stem}.pdb"
        if not out_pdb.exists():
            out_pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")

    print(f"Prepared {len(chain_seqs)} valid single-chain antigen PDBs for DiscoTope-3.0.")

    # Run official DiscoTope-3.0 in chunks so one bad PDB cannot abort all batches
    sys.path.insert(0, str(dt3_repo_dir))
    import torch
    from discotope3 import main as dt3_main
    from discotope3.make_dataset import Discotope_Dataset_web

    models_dir = dt3_repo_dir / "models"
    models = dt3_main.load_models(str(models_dir), num_models=100)
    gam_len = dt3_main.load_gam_model(str(models_dir / "gam_len_to_mean.pkl"))
    gam_surf = dt3_main.load_gam_model(str(models_dir / "gam_surface_to_std.pkl"))

    all_stems = sorted([f"{pid}__{ch}" for (pid, ch) in chain_seqs.keys()])
    pending_stems = [s for s in all_stems if not (dt3_out_dir / f"{s}_discotope3.csv").exists()]
    print(f"DiscoTope-3.0 pending chains: {len(pending_stems)}/{len(all_stems)}")

    def _run_chunk(stems: List[str], chunk_dir: Path):
        chunk_dir.mkdir(parents=True, exist_ok=True)
        for f in chunk_dir.glob("*"):
            f.unlink()
        for s in stems:
            src = chain_pdb_dir / f"{s}.pdb"
            dst = chunk_dir / f"{s}.pdb"
            os.symlink(src, dst) if hasattr(os, "symlink") and os.name != "nt" else dst.write_text(src.read_text())
        ds = Discotope_Dataset_web(
            str(chunk_dir),
            structure_type="solved",
            check_existing_embeddings=True,
            save_embeddings=False,
            cpu_only=False,
            max_gpu_pdb_length=1500,
            verbose=0,
        )
        valid_items = [ds[i] for i in range(len(ds)) if ds[i]["X_arr"] is not False]
        if not valid_items:
            return
        X_all = np.concatenate([it["X_arr"] for it in valid_items])
        y_all = dt3_main.predict_using_models(models, X_all)
        df_all = pd.concat([it["df_stats"] for it in valid_items])
        df_all.insert(4, "DiscoTope-3.0_score", y_all)
        df_all.insert(5, "calibrated_score", np.nan)
        df_all.insert(6, "epitope", np.nan)
        start = 0
        for it in valid_items:
            L = len(it["X_arr"])
            pid_stem = it["pdb_id"]
            sub_df = df_all.iloc[start : start + L].copy()
            start += L
            try:
                cal = dt3_main.normalize_scores(sub_df, gam_len, gam_surf)
                sub_df["calibrated_score"] = cal
            except Exception:
                sub_df["calibrated_score"] = sub_df["DiscoTope-3.0_score"]
            sub_df.to_csv(dt3_out_dir / f"{pid_stem}_discotope3.csv", index=False)

    chunk_tmp = work_root / "chunk_tmp"
    for idx in range(0, len(pending_stems), batch_size):
        batch = pending_stems[idx : idx + batch_size]
        try:
            _run_chunk(batch, chunk_tmp)
        except Exception as exc:
            print(f"Batch {idx} failed ({exc}); retrying items individually...")
            for single in batch:
                try:
                    _run_chunk([single], chunk_tmp)
                except Exception as exc2:
                    print(f"  Skipping chain {single}: {exc2}")
        done = sum(1 for s in all_stems if (dt3_out_dir / f"{s}_discotope3.csv").exists())
        print(f"  DiscoTope-3.0 progress: {min(idx + len(batch), len(pending_stems))}/{len(pending_stems)} (csvs={done})")

    torch.cuda.empty_cache()

    # Read predicted scores per (pdb_id, chain) and align to rec["ag_seq"]
    chain_pred_cache: Dict[Tuple[str, str], np.ndarray] = {}
    for (pid, ch), target_seq in chain_seqs.items():
        csv_p = dt3_out_dir / f"{pid}__{ch}_discotope3.csv"
        if not csv_p.exists():
            continue
        df_c = pd.read_csv(csv_p)
        pred_seq = "".join(str(x) for x in df_c["residue"].tolist())
        scores = df_c["DiscoTope-3.0_score"].to_numpy(dtype=np.float32)
        chain_pred_cache[(pid, ch)] = _align_chain_scores(target_seq, pred_seq, scores)

    complex_preds: Dict[str, np.ndarray] = {}
    for rows in splits_data.values():
        for r in rows:
            pid = r["pdb_id"].lower()
            parts = []
            ok = True
            for ch in r["ag_chains"]:
                arr = chain_pred_cache.get((pid, ch))
                if arr is None:
                    ok = False
                    break
                parts.append(arr)
            if ok and parts:
                full_vec = np.concatenate(parts)
                if len(full_vec) == len(r["ag_seq"]):
                    complex_preds[r["complex_id"]] = full_vec

    print(f"Aligned DiscoTope-3.0 predictions for {len(complex_preds)} complexes.")
    return _evaluate_and_save_predictions(
        splits_data,
        complex_preds,
        model_name="DiscoTope3",
        out_per_complex=out_dir / "per_complex" / "DiscoTope3_s42.csv",
        seed=42,
    )


def compute_wilcoxon_vs_full(results_dir: Path, external_models: List[str]):
    """Compute two-sided paired Wilcoxon tests comparing Full_Model (3-seed avg) against external SOTA."""
    pc_dir = results_dir / "per_complex"
    seed_dfs = [pd.read_csv(pc_dir / f"Full_Model_s{s}.csv") for s in (42, 43, 44) if (pc_dir / f"Full_Model_s{s}.csv").exists()]
    if not seed_dfs:
        print("Warning: Full_Model per_complex CSVs not found locally; skipping Wilcoxon calculation.")
        return

    full_df = pd.concat(seed_dfs, ignore_index=True).groupby(["split", "complex_id"], as_index=False)[["ep_auroc", "ep_auprc"]].mean()
    rows = []
    for ext in external_models:
        ext_p = pc_dir / f"{ext}_s42.csv"
        if not ext_p.exists():
            continue
        ext_df = pd.read_csv(ext_p).groupby(["split", "complex_id"], as_index=False)[["ep_auroc", "ep_auprc"]].mean()
        for split_name in EVAL_SPLITS:
            a = full_df[full_df["split"] == split_name]
            b = ext_df[ext_df["split"] == split_name]
            merged = pd.merge(a, b, on="complex_id", suffixes=("_full", "_ext"))
            if len(merged) < 10:
                continue
            d_auc = merged["ep_auroc_full"].values - merged["ep_auroc_ext"].values
            d_prc = merged["ep_auprc_full"].values - merged["ep_auprc_ext"].values
            _, p_auc = wilcoxon(d_auc) if np.any(d_auc != 0) else (0.0, 1.0)
            _, p_prc = wilcoxon(d_prc) if np.any(d_prc != 0) else (0.0, 1.0)
            rows.append({
                "reference": "Full_Model",
                "comparator": ext,
                "split": split_name,
                "n_common": int(len(merged)),
                "delta_ep_auroc": float(np.mean(d_auc)),
                "p_ep_auroc": float(p_auc),
                "delta_ep_auprc": float(np.mean(d_prc)),
                "p_ep_auprc": float(p_prc),
            })
            print(
                f"Wilcoxon Full_Model vs {ext:12s} | {split_name:22s} (n={len(merged):3d}) | "
                f"dAUROC={np.mean(d_auc):+.4f} (p={p_auc:.2e}) | dAUPRC={np.mean(d_prc):+.4f} (p={p_prc:.2e})"
            )

    if rows:
        out_w = results_dir / "sota_wilcoxon_pvalues.csv"
        pd.DataFrame(rows).to_csv(out_w, index=False)
        print(f"Saved external SOTA Wilcoxon p-values to {out_w}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark external SOTA conformational epitope tools (BepiPred-3.0, DiscoTope-3.0).")
    parser.add_argument("--lite_splits", type=Path, default=BASE_DIR / "data" / "eval_splits_lite.json.gz")
    parser.add_argument("--out_dir", type=Path, default=BASE_DIR / "results")
    parser.add_argument("--dt3_dir", type=Path, default=BASE_DIR / "DiscoTope-3.0")
    parser.add_argument("--run_bepipred3", action="store_true")
    parser.add_argument("--run_discotope3", action="store_true")
    parser.add_argument("--wilcoxon_only", action="store_true")
    args = parser.parse_args()

    all_rows = []
    if not args.wilcoxon_only:
        splits_data = load_eval_splits(args.lite_splits)
        if args.run_bepipred3:
            all_rows.extend(run_bepipred3(splits_data, args.out_dir))
        if args.run_discotope3:
            all_rows.extend(run_discotope3(splits_data, args.out_dir, args.dt3_dir))
        if all_rows:
            sota_csv = args.out_dir / "sota_external_summary.csv"
            pd.DataFrame(all_rows).to_csv(sota_csv, index=False)
            print(f"Saved external SOTA summary to {sota_csv}")

    compute_wilcoxon_vs_full(args.out_dir, ["BepiPred3", "DiscoTope3"])


if __name__ == "__main__":
    main()
