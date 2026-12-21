"""
Phase 1b: Rigorous homology-reduced clustering (MMseqs2 or exact sequence-identity
fallback) and strict anti-leakage dataset splitting.

Produces:
  - train.jsonl / val.jsonl
  - test_unseen_antigen.jsonl
  - test_unseen_antibody.jsonl
  - test_both_unseen.jsonl
  - test_time_split.jsonl          (all post-cutoff complexes)
  - test_time_split_novel.jsonl    (post-cutoff complexes with unseen antigen clusters)
  - test_sarscov2_holdout.jsonl    (100% held-out SARS-CoV-2 Spike/RBD clusters)
  - split_audit.json               (automated zero-leakage verification report)
"""

import argparse
import json
import random
import shutil
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Set, Tuple


def kmer_set(seq: str, k: int = 3) -> Set[str]:
    if len(seq) < k:
        return {seq}
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def kmer_containment(a: Set[str], b: Set[str]) -> float:
    """Containment similarity handles domain-vs-full-protein matching (e.g. RBD vs Spike)."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _mmseqs_cluster(sequences: List[str], min_seq_id: float, coverage: float = 0.8, cov_mode: int = 1) -> List[int]:
    """Run MMseqs2 easy-cluster and return integer cluster IDs aligned with `sequences`."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fasta = tmp / "seqs.fasta"
        out_prefix = tmp / "clu"
        work_dir = tmp / "work"
        work_dir.mkdir()

        with open(fasta, "w", encoding="utf-8") as f:
            for idx, seq in enumerate(sequences):
                f.write(f">s{idx}\n{seq}\n")

        cmd = [
            "mmseqs", "easy-cluster",
            str(fasta), str(out_prefix), str(work_dir),
            "--min-seq-id", str(min_seq_id),
            "-c", str(coverage),
            "--cov-mode", str(cov_mode),
            "-v", "0",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        tsv = tmp / "clu_cluster.tsv"
        rep_to_id: Dict[str, int] = {}
        member_to_cid: Dict[int, int] = {}
        with open(tsv, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) != 2:
                    continue
                rep, mem = parts
                if rep not in rep_to_id:
                    rep_to_id[rep] = len(rep_to_id)
                mem_idx = int(mem[1:])
                member_to_cid[mem_idx] = rep_to_id[rep]

        return [member_to_cid.get(i, len(rep_to_id) + i) for i in range(len(sequences))]


def _exact_identity_greedy_cluster(
    sequences: List[str],
    min_seq_id: float = 0.30,
    domain_containment: bool = True,
) -> List[int]:
    """
    Zero-dependency fallback clustering using k-mer containment prefilter followed by
    alignment identity check (SequenceMatcher on shortest-vs-longest window).
    Processes longest sequences first (CD-HIT style) so domains cluster under full proteins.
    """
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]), reverse=True)
    reps_seq: List[str] = []
    reps_km: List[Set[str]] = []
    cids = [-1] * len(sequences)

    kmer_prefilter = max(0.15, min_seq_id * 0.55)
    for idx in order:
        seq = sequences[idx]
        ks = kmer_set(seq, k=3)
        assigned = -1
        for cid, (rseq, rks) in enumerate(zip(reps_seq, reps_km)):
            sim_k = kmer_containment(ks, rks) if domain_containment else (len(ks & rks) / max(1, len(ks | rks)))
            if sim_k < kmer_prefilter:
                continue
            # Fast subsequence containment or exact global/local identity estimate
            if domain_containment and seq in rseq:
                assigned = cid
                break
            if len(seq) <= 1600 and len(rseq) <= 1600:
                sm = SequenceMatcher(None, seq, rseq, autojunk=False)
                denom = min(len(seq), len(rseq)) if domain_containment else max(len(seq), len(rseq))
                matches = sum(b.size for b in sm.get_matching_blocks())
                if matches / max(1, denom) >= min_seq_id:
                    assigned = cid
                    break
            elif sim_k >= min_seq_id:
                assigned = cid
                break

        if assigned == -1:
            assigned = len(reps_seq)
            reps_seq.append(seq)
            reps_km.append(ks)
        cids[idx] = assigned
    return cids


def cluster_sequences(
    sequences: List[str],
    min_seq_id: float,
    domain_containment: bool = True,
) -> Tuple[List[int], str]:
    """Cluster sequences with MMseqs2 if available, otherwise exact identity greedy clustering."""
    if not sequences:
        return [], "empty"
    if shutil.which("mmseqs") is not None:
        try:
            cov_mode = 1 if domain_containment else 0
            return _mmseqs_cluster(sequences, min_seq_id=min_seq_id, coverage=0.8, cov_mode=cov_mode), "mmseqs2"
        except Exception:
            pass
    return _exact_identity_greedy_cluster(sequences, min_seq_id=min_seq_id, domain_containment=domain_containment), "exact_id_greedy"


def greedy_cluster(sequences: List[str], threshold: float = 0.25) -> List[int]:
    """Backward-compatible helper for tests."""
    cids, _ = cluster_sequences(sequences, min_seq_id=threshold, domain_containment=True)
    return cids


def split_complexes(
    records: List[dict],
    ag_seq_id: float = 0.30,
    ab_seq_id: float = 0.70,
    time_cutoff: str = "2023-06-01",
    holdout_sarscov2: bool = True,
    seed: int = 42,
) -> Tuple[Dict[str, List[dict]], dict]:
    """
    Globally cluster ALL complexes first (antigens at 30% seq-id, Fv antibodies at 70% seq-id),
    then assign strict leakage-free splits including a 100% out-of-distribution SARS-CoV-2
    holdout and annotated temporal split.
    """
    rng = random.Random(seed)
    records = [dict(r) for r in records]

    # 1. Global clustering across ALL records so homology is tracked across temporal & OOD splits
    ag_clusters, ag_backend = cluster_sequences([r["ag_seq"] for r in records], min_seq_id=ag_seq_id, domain_containment=True)
    ab_clusters, ab_backend = cluster_sequences([r["ab_seq"] for r in records], min_seq_id=ab_seq_id, domain_containment=False)

    for rec, ag_c, ab_c in zip(records, ag_clusters, ab_clusters):
        rec["ag_cluster"] = int(ag_c)
        rec["ab_cluster"] = int(ab_c)
        if "pdb_id" not in rec:
            rec["pdb_id"] = rec["complex_id"].split("_")[1].lower()[:4] if "_" in rec["complex_id"] else rec["complex_id"]

    # 2. Hold out ALL antigen clusters containing SARS-CoV-2 complexes (strict OOD case study)
    sars_ag_clusters: Set[int] = set()
    if holdout_sarscov2:
        for rec in records:
            if rec.get("is_sarscov2") or str(rec.get("complex_id", "")).startswith("sarscov2_"):
                sars_ag_clusters.add(rec["ag_cluster"])

    sarscov2_holdout: List[dict] = []
    non_sars: List[dict] = []
    for rec in records:
        if rec["ag_cluster"] in sars_ag_clusters:
            sarscov2_holdout.append(rec)
        else:
            non_sars.append(rec)

    # 3. Separate temporal split (post-cutoff)
    remaining: List[dict] = []
    time_split: List[dict] = []
    for rec in non_sars:
        dt = str(rec.get("date", ""))
        if len(dt) == 10 and dt >= time_cutoff:
            time_split.append(rec)
        else:
            remaining.append(rec)

    # 4. Homology-reduced split on pre-cutoff complexes
    unique_ag = sorted({r["ag_cluster"] for r in remaining})
    unique_ab = sorted({r["ab_cluster"] for r in remaining})
    rng.shuffle(unique_ag)
    rng.shuffle(unique_ab)

    n_ag_test = max(1, int(0.15 * len(unique_ag))) if len(unique_ag) > 2 else 0
    n_ab_test = max(1, int(0.15 * len(unique_ab))) if len(unique_ab) > 2 else 0
    held_ag = set(unique_ag[:n_ag_test])
    held_ab = set(unique_ab[:n_ab_test])

    splits: Dict[str, List[dict]] = {
        "train": [],
        "val": [],
        "test_unseen_antigen": [],
        "test_unseen_antibody": [],
        "test_both_unseen": [],
        "test_time_split": time_split,
        "test_time_split_novel": [],
        "test_sarscov2_holdout": sarscov2_holdout,
    }

    train_pool: List[dict] = []
    for rec in remaining:
        in_ag = rec["ag_cluster"] in held_ag
        in_ab = rec["ab_cluster"] in held_ab
        if in_ag and in_ab:
            splits["test_both_unseen"].append(rec)
        elif in_ag:
            splits["test_unseen_antigen"].append(rec)
        elif in_ab:
            splits["test_unseen_antibody"].append(rec)
        else:
            train_pool.append(rec)

    # Split train_pool into train (88%) and val (12%) strictly by antigen cluster
    train_ag = sorted({r["ag_cluster"] for r in train_pool})
    rng.shuffle(train_ag)
    val_ag = set(train_ag[: max(1, int(0.12 * len(train_ag)))]) if len(train_ag) > 1 else set()
    for rec in train_pool:
        if rec["ag_cluster"] in val_ag:
            splits["val"].append(rec)
        else:
            splits["train"].append(rec)

    # 5. Enforce zero PDB ID overlap between train/val and ANY test split
    test_pdbs: Set[str] = set()
    for tname in ("test_unseen_antigen", "test_unseen_antibody", "test_both_unseen", "test_time_split", "test_sarscov2_holdout"):
        for r in splits[tname]:
            test_pdbs.add(r["pdb_id"])
    splits["train"] = [r for r in splits["train"] if r["pdb_id"] not in test_pdbs]
    splits["val"] = [r for r in splits["val"] if r["pdb_id"] not in test_pdbs]

    # 6. Annotate temporal split novelty against train+val clusters
    tv_ag = {r["ag_cluster"] for r in splits["train"] + splits["val"]}
    tv_ab = {r["ab_cluster"] for r in splits["train"] + splits["val"]}
    for rec in splits["test_time_split"]:
        ag_seen = rec["ag_cluster"] in tv_ag
        ab_seen = rec["ab_cluster"] in tv_ab
        if not ag_seen and not ab_seen:
            rec["time_novelty"] = "both_novel"
        elif not ag_seen:
            rec["time_novelty"] = "unseen_ag"
        elif not ab_seen:
            rec["time_novelty"] = "unseen_ab"
        else:
            rec["time_novelty"] = "seen_both"
        if not ag_seen:
            splits["test_time_split_novel"].append(rec)

    # 7. Automated leakage audit
    tr_ag = {r["ag_cluster"] for r in splits["train"]}
    tr_ab = {r["ab_cluster"] for r in splits["train"]}
    tr_pdbs = {r["pdb_id"] for r in splits["train"]}

    audit = {
        "clustering_backend": {"antigen": ag_backend, "antibody": ab_backend},
        "thresholds": {"ag_seq_id": ag_seq_id, "ab_seq_id": ab_seq_id, "time_cutoff": time_cutoff},
        "counts": {k: len(v) for k, v in splits.items()},
        "unique_clusters": {
            "total_ag_clusters": len(set(ag_clusters)),
            "total_ab_clusters": len(set(ab_clusters)),
            "sarscov2_heldout_ag_clusters": len(sars_ag_clusters),
        },
        "leakage_checks": {
            "shared_pdb_train_vs_any_test": len(tr_pdbs & test_pdbs),
            "shared_ag_cluster_train_vs_unseen_ag": len(tr_ag & {r["ag_cluster"] for r in splits["test_unseen_antigen"]}),
            "shared_ag_cluster_train_vs_both_unseen": len(tr_ag & {r["ag_cluster"] for r in splits["test_both_unseen"]}),
            "shared_ab_cluster_train_vs_unseen_ab": len(tr_ab & {r["ab_cluster"] for r in splits["test_unseen_antibody"]}),
            "shared_ab_cluster_train_vs_both_unseen": len(tr_ab & {r["ab_cluster"] for r in splits["test_both_unseen"]}),
            "shared_ag_cluster_train_vs_sarscov2_holdout": len(tr_ag & {r["ag_cluster"] for r in splits["test_sarscov2_holdout"]}),
            "shared_ag_cluster_train_vs_time_novel": len(tr_ag & {r["ag_cluster"] for r in splits["test_time_split_novel"]}),
            "sarscov2_in_train": sum(1 for r in splits["train"] if r.get("is_sarscov2")),
        },
    }
    for check_name, count in audit["leakage_checks"].items():
        if count != 0:
            raise AssertionError(f"Data leakage detected in {check_name}: {count}")

    return splits, audit


def main():
    parser = argparse.ArgumentParser(description="Cluster and split Ab-Ag complexes with strict anti-leakage verification.")
    parser.add_argument("--input", type=Path, default=Path("research_ab_epitope/data/complexes.jsonl"))
    parser.add_argument("--out_dir", type=Path, default=Path("research_ab_epitope/data/splits"))
    parser.add_argument("--ag_seq_id", type=float, default=0.30)
    parser.add_argument("--ab_seq_id", type=float, default=0.70)
    parser.add_argument("--time_cutoff", type=str, default="2023-06-01")
    parser.add_argument("--no_holdout_sarscov2", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    splits, audit = split_complexes(
        records,
        ag_seq_id=args.ag_seq_id,
        ab_seq_id=args.ab_seq_id,
        time_cutoff=args.time_cutoff,
        holdout_sarscov2=not args.no_holdout_sarscov2,
        seed=args.seed,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        out_path = args.out_dir / f"{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        print(f"{name:24s}: {len(items)} complexes")

    audit_path = args.out_dir / "split_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Clustering backend: {audit['clustering_backend']} | All leakage checks = 0 -> saved {audit_path}")


if __name__ == "__main__":
    main()
