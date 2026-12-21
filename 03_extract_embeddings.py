"""
Phase 2: Extract per-residue protein language model embeddings on GPU (float16)
and 10D 3D surface/protrusion/RSA/side-chain-orientation geometric features from
C-alpha, C-beta, and unbound Shrake-Rupley RSA, storing everything in HDF5.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import numpy as np
import torch
from scipy.spatial.distance import cdist
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def compute_3d_surface_features(
    ag_ca: np.ndarray,
    ag_cb: Optional[np.ndarray] = None,
    ag_rsa: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute 10 rotation/translation-invariant 3D surface, protrusion, RSA, and
    side-chain orientation features for each antigen residue:
      0-2: Normalized neighbor counts within 8A, 12A, 16A (buriedness proxy)
      3:   Normalized distance to global protein centroid
      4:   Protrusion distance from local 12A neighborhood centroid
      5:   Outward protrusion alignment (cosine with global-to-residue vector)
      6:   Mean distance to k=8 nearest neighbors (normalized)
      7:   Std distance to k=8 nearest neighbors (normalized)
      8:   Unbound Shrake-Rupley Relative Solvent Accessibility (RSA)
      9:   Side-chain outward orientation cosine: cos(CB - CA, local_outward)
    """
    n = len(ag_ca)
    if n == 0:
        return np.zeros((0, 10), dtype=np.float16)

    coords = np.asarray(ag_ca, dtype=np.float32)
    dmat = cdist(coords, coords)

    n8 = ((dmat <= 8.0).sum(axis=1) - 1).clip(min=0) / 15.0
    n12_raw = ((dmat <= 12.0).sum(axis=1) - 1).clip(min=0)
    n12 = n12_raw / 35.0
    n16 = ((dmat <= 16.0).sum(axis=1) - 1).clip(min=0) / 65.0

    global_center = coords.mean(axis=0, keepdims=True)
    global_vec = coords - global_center
    global_dist = np.linalg.norm(global_vec, axis=1)
    max_gdist = max(float(global_dist.max()), 1.0)
    global_dist_norm = global_dist / max_gdist

    within_12 = (dmat <= 12.0).astype(np.float32)
    counts_12 = within_12.sum(axis=1, keepdims=True).clip(min=1.0)
    local_center = (within_12 @ coords) / counts_12
    local_vec = coords - local_center
    local_norm = np.linalg.norm(local_vec, axis=1)
    local_dist = local_norm / 12.0

    dot = (local_vec * global_vec).sum(axis=1)
    denom = (local_norm * global_dist).clip(min=1e-6)
    protrusion_cos = dot / denom

    k = min(9, n)
    sorted_d = np.sort(dmat, axis=1)[:, 1:k] if k > 1 else np.zeros((n, 1), dtype=np.float32)
    knn_mean = sorted_d.mean(axis=1) / 12.0
    knn_std = sorted_d.std(axis=1) / 6.0

    if ag_rsa is not None and len(ag_rsa) == n:
        rsa_feat = np.clip(np.asarray(ag_rsa, dtype=np.float32), 0.0, 1.5)
    else:
        rsa_feat = np.clip((26.0 - n12_raw) / 22.0, 0.0, 1.0).astype(np.float32)

    if ag_cb is not None and len(ag_cb) == n:
        cb_coords = np.asarray(ag_cb, dtype=np.float32)
        sc_vec = cb_coords - coords
        sc_norm = np.linalg.norm(sc_vec, axis=1).clip(min=1e-6)
        sc_outward_cos = (sc_vec * local_vec).sum(axis=1) / (sc_norm * local_norm.clip(min=1e-6))
    else:
        sc_outward_cos = np.zeros(n, dtype=np.float32)

    feats = np.stack(
        [n8, n12, n16, global_dist_norm, local_dist, protrusion_cos, knn_mean, knn_std, rsa_feat, sc_outward_cos],
        axis=1,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float16)


def load_plm(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def embed_sequence(
    seq: str,
    tokenizer,
    model,
    device: torch.device,
    max_len: int = 1022,
    space_separate: bool = False,
) -> np.ndarray:
    """Extract per-residue embeddings (L, D) without special BOS/EOS tokens."""
    if len(seq) == 0:
        hidden = getattr(model.config, "hidden_size", 768)
        return np.zeros((0, hidden), dtype=np.float16)

    max_pos = getattr(model.config, "max_position_embeddings", 1024)
    pad_id = getattr(model.config, "pad_token_id", 1) or 0
    model_type = getattr(model.config, "model_type", "")
    pos_offset = (pad_id + 1) if model_type == "roberta" else 2
    effective_max_len = min(max_len, max(1, max_pos - pos_offset - 2))

    seq_trunc = seq[:effective_max_len]
    if space_separate:
        vocab = tokenizer.get_vocab()
        vocab_size = getattr(model.config, "vocab_size", len(vocab))
        clean_aas = [aa if (aa in vocab and vocab[aa] < vocab_size) else "A" for aa in seq_trunc]
        seq_input = " ".join(clean_aas)
    else:
        seq_input = seq_trunc

    inputs = tokenizer(seq_input, return_tensors="pt", add_special_tokens=True).to(device)
    outputs = model(**inputs).last_hidden_state[0]
    emb = outputs[1 : 1 + len(seq_trunc)].detach().cpu().numpy().astype(np.float16)
    if len(seq) > len(seq_trunc):
        pad = np.zeros((len(seq) - len(seq_trunc), emb.shape[1]), dtype=np.float16)
        emb = np.vstack([emb, pad])
    return emb


def main():
    parser = argparse.ArgumentParser(description="Extract ESM-2 / AbLang residue embeddings + 10D 3D surface features.")
    parser.add_argument("--splits_dir", type=Path, default=Path("research_ab_epitope/data/splits"))
    parser.add_argument("--out_h5", type=Path, default=Path("research_ab_epitope/data/embeddings.h5"))
    parser.add_argument("--ag_model", type=str, default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--ab_model", type=str, default="ablang")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | ag_model={args.ag_model} | ab_model={args.ab_model}")

    records_by_id: Dict[str, dict] = {}
    for jsonl_file in sorted(args.splits_dir.glob("*.jsonl")):
        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    records_by_id[rec["complex_id"]] = rec
    records = list(records_by_id.values())

    is_ablang = args.ab_model.lower() == "ablang"
    ag_tok, ag_mod = load_plm(args.ag_model, device)
    if is_ablang:
        ab_h_tok, ab_h_mod = load_plm("qilowoq/AbLang_heavy", device)
        ab_l_tok, ab_l_mod = load_plm("qilowoq/AbLang_light", device)
    elif args.ab_model == args.ag_model:
        ab_h_tok, ab_h_mod = ag_tok, ag_mod
        ab_l_tok, ab_l_mod = ag_tok, ag_mod
    else:
        ab_h_tok, ab_h_mod = load_plm(args.ab_model, device)
        ab_l_tok, ab_l_mod = ab_h_tok, ab_h_mod

    ag_cache: Dict[str, np.ndarray] = {}
    h_cache: Dict[str, np.ndarray] = {}
    l_cache: Dict[str, np.ndarray] = {}

    args.out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.out_h5, "w") as hf:
        for rec in tqdm(records, desc="Extracting embeddings + 10D 3D features"):
            cid = rec["complex_id"]
            ag_seq = rec["ag_seq"]
            if ag_seq not in ag_cache:
                ag_cache[ag_seq] = embed_sequence(ag_seq, ag_tok, ag_mod, device)
            ag_emb = ag_cache[ag_seq]

            h_seq = rec["h_seq"]
            if h_seq not in h_cache:
                h_cache[h_seq] = embed_sequence(h_seq, ab_h_tok, ab_h_mod, device, space_separate=is_ablang)
            h_emb = h_cache[h_seq]

            l_seq = rec.get("l_seq", "")
            if l_seq:
                if l_seq not in l_cache:
                    l_cache[l_seq] = embed_sequence(l_seq, ab_l_tok, ab_l_mod, device, space_separate=is_ablang)
                l_emb = l_cache[l_seq]
                ab_emb = np.vstack([h_emb, l_emb])
            else:
                ab_emb = h_emb

            ag_ca = np.asarray(rec["ag_ca"], dtype=np.float32)
            ag_cb = np.asarray(rec["ag_cb"], dtype=np.float32) if "ag_cb" in rec else None
            ag_rsa = np.asarray(rec["ag_rsa"], dtype=np.float32) if "ag_rsa" in rec else None
            ag_geom = compute_3d_surface_features(ag_ca, ag_cb=ag_cb, ag_rsa=ag_rsa)

            grp = hf.create_group(cid)
            grp.create_dataset("ag_emb", data=ag_emb, compression="gzip")
            grp.create_dataset("ab_emb", data=ab_emb, compression="gzip")
            grp.create_dataset("ag_geom", data=ag_geom, compression="gzip")
            grp.create_dataset("ag_ca", data=ag_ca.astype(np.float16), compression="gzip")
            if ag_rsa is not None:
                grp.create_dataset("ag_rsa", data=ag_rsa.astype(np.float16), compression="gzip")

    print(f"Saved embeddings + 10D 3D features for {len(records)} unique complexes to {args.out_h5}")


if __name__ == "__main__":
    main()
