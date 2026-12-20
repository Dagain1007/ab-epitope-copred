"""
Phase 1b: Homology-reduced clustering & strict anti-leakage splitting.

Clusters Antigens (~35-40% identity) and Antibodies (~75% identity) to produce:
  - train / val
  - test_unseen_antigen
  - test_unseen_antibody
  - test_both_unseen
  - test_time_split
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Set


def kmer_set(seq: str, k: int = 3) -> Set[str]:
    if len(seq) < k:
        return {seq}
    return {seq[i:i + k] for i in range(len(seq) - k + 1)}


def kmer_jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def greedy_cluster(sequences: List[str], threshold: float = 0.25) -> List[int]:
    """
    Greedy sequence clustering using k-mer Jaccard similarity as a fast,
    zero-dependency proxy (maps roughly: Jaccard >= 0.25 ~ 35-40% seq id for k=3;
    Jaccard >= 0.60 ~ 75% seq id).
    """
    reps: List[Set[str]] = []
    cluster_ids: List[int] = []
    for seq in sequences:
        ks = kmer_set(seq, k=3)
        assigned = -1
        for cid, rep_ks in enumerate(reps):
            if kmer_jaccard(ks, rep_ks) >= threshold:
                assigned = cid
                break
        if assigned == -1:
            assigned = len(reps)
            reps.append(ks)
        cluster_ids.append(assigned)
    return cluster_ids


def split_complexes(
    records: List[dict],
    ag_threshold: float = 0.25,
    ab_threshold: float = 0.60,
    time_cutoff: str = "2023-06-01",
    seed: int = 42,
) -> Dict[str, List[dict]]:
    """Assign each complex to a leakage-free split."""
    rng = random.Random(seed)

    # Separate temporal split first if dates are available
    remaining = []
    time_split = []
    for rec in records:
        dt = str(rec.get("date", ""))
        if len(dt) == 10 and dt >= time_cutoff:
            time_split.append(rec)
        else:
            remaining.append(rec)

    ag_clusters = greedy_cluster([r["ag_seq"] for r in remaining], threshold=ag_threshold)
    ab_clusters = greedy_cluster([r["ab_seq"] for r in remaining], threshold=ab_threshold)

    for rec, ag_c, ab_c in zip(remaining, ag_clusters, ab_clusters):
        rec["ag_cluster"] = ag_c
        rec["ab_cluster"] = ab_c

    unique_ag = sorted(set(ag_clusters))
    unique_ab = sorted(set(ab_clusters))
    rng.shuffle(unique_ag)
    rng.shuffle(unique_ab)

    n_ag_test = max(1, int(0.15 * len(unique_ag)))
    n_ab_test = max(1, int(0.15 * len(unique_ab)))
    held_ag = set(unique_ag[:n_ag_test])
    held_ab = set(unique_ab[:n_ab_test])

    splits: Dict[str, List[dict]] = {
        "train": [],
        "val": [],
        "test_unseen_antigen": [],
        "test_unseen_antibody": [],
        "test_both_unseen": [],
        "test_time_split": time_split,
    }

    train_pool = []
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

    # Split train_pool into train (88%) and val (12%) by antigen cluster
    train_ag = sorted({r["ag_cluster"] for r in train_pool})
    rng.shuffle(train_ag)
    val_ag = set(train_ag[:max(1, int(0.12 * len(train_ag)))]) if len(train_ag) > 1 else set()
    for rec in train_pool:
        if rec["ag_cluster"] in val_ag:
            splits["val"].append(rec)
        else:
            splits["train"].append(rec)

    return splits


def main():
    parser = argparse.ArgumentParser(description="Cluster and split Ab-Ag complexes without leakage.")
    parser.add_argument("--input", type=Path, default=Path("research_ab_epitope/data/complexes.jsonl"))
    parser.add_argument("--out_dir", type=Path, default=Path("research_ab_epitope/data/splits"))
    parser.add_argument("--time_cutoff", type=str, default="2023-06-01")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    splits = split_complexes(records, time_cutoff=args.time_cutoff)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        out_path = args.out_dir / f"{name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
        print(f"{name:22s}: {len(items)} complexes")


if __name__ == "__main__":
    main()
