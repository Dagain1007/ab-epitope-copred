"""
Phase 2: Extract per-residue protein language model embeddings on GPU (float16)
and store them in an HDF5 file keyed by complex_id.

Supports:
  - Antigen: facebook/esm2_t33_650M_UR50D (or esm2_t12_35M_UR50D for fast runs)
  - Antibody: AbLang (qilowoq/AbLang_heavy + qilowoq/AbLang_light) or ESM-2
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def load_plm(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def embed_sequence(seq: str, tokenizer, model, device: torch.device, max_len: int = 1022) -> np.ndarray:
    """Extract per-residue embeddings (L, D) without special BOS/EOS tokens."""
    # Truncate gracefully if antigen exceeds transformer context window
    seq_trunc = seq[:max_len]
    inputs = tokenizer(seq_trunc, return_tensors="pt", add_special_tokens=True).to(device)
    outputs = model(**inputs).last_hidden_state[0]
    # Strip [CLS]/BOS and [EOS] tokens
    emb = outputs[1 : 1 + len(seq_trunc)].detach().cpu().numpy().astype(np.float16)
    if len(seq) > max_len:
        pad = np.zeros((len(seq) - max_len, emb.shape[1]), dtype=np.float16)
        emb = np.vstack([emb, pad])
    return emb


def main():
    parser = argparse.ArgumentParser(description="Extract ESM-2 / AbLang residue embeddings.")
    parser.add_argument("--splits_dir", type=Path, default=Path("research_ab_epitope/data/splits"))
    parser.add_argument("--out_h5", type=Path, default=Path("research_ab_epitope/data/embeddings.h5"))
    parser.add_argument("--ag_model", type=str, default="facebook/esm2_t12_35M_UR50D")
    parser.add_argument("--ab_model", type=str, default="facebook/esm2_t12_35M_UR50D",
                        help="Set to 'ablang' to use qilowoq/AbLang_heavy & AbLang_light, or any HF model ID")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    records: List[dict] = []
    for jsonl_file in sorted(args.splits_dir.glob("*.jsonl")):
        with open(jsonl_file, "r", encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())

    ag_tok, ag_mod = load_plm(args.ag_model, device)
    if args.ab_model.lower() == "ablang":
        ab_h_tok, ab_h_mod = load_plm("qilowoq/AbLang_heavy", device)
        ab_l_tok, ab_l_mod = load_plm("qilowoq/AbLang_light", device)
    elif args.ab_model == args.ag_model:
        ab_h_tok, ab_h_mod = ag_tok, ag_mod
        ab_l_tok, ab_l_mod = ag_tok, ag_mod
    else:
        ab_h_tok, ab_h_mod = load_plm(args.ab_model, device)
        ab_l_tok, ab_l_mod = ab_h_tok, ab_h_mod

    ag_cache: Dict[str, np.ndarray] = {}
    args.out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.out_h5, "w") as hf:
        for rec in tqdm(records, desc="Extracting embeddings"):
            cid = rec["complex_id"]
            if cid in hf:
                continue
            ag_seq = rec["ag_seq"]
            if ag_seq not in ag_cache:
                ag_cache[ag_seq] = embed_sequence(ag_seq, ag_tok, ag_mod, device)
            ag_emb = ag_cache[ag_seq]

            h_emb = embed_sequence(rec["h_seq"], ab_h_tok, ab_h_mod, device)
            l_emb = embed_sequence(rec["l_seq"], ab_l_tok, ab_l_mod, device)
            ab_emb = np.vstack([h_emb, l_emb])

            grp = hf.create_group(cid)
            grp.create_dataset("ag_emb", data=ag_emb, compression="gzip")
            grp.create_dataset("ab_emb", data=ab_emb, compression="gzip")

    print(f"Saved embeddings for {len(records)} complexes to {args.out_h5}")


if __name__ == "__main__":
    main()
