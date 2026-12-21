"""
Phase 1a: Fetch SAbDab metadata, parse 3D PDB/mmCIF antibody-antigen complexes,
and compute heavy-atom contact labels (<= 4.5 A) for Epitope and Paratope.

Supports both SAbDab downloads and local bcell_conformational_benchmark archives
(e.g. SARS-CoV-2-nAbs.zip and PDB/PDB*.zip).
"""

import argparse
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import urllib.request
from scipy.spatial.distance import cdist

SABDAB_SUMMARY_URL = "https://sabdab.opig.stats.ox.ac.uk/api/download/all-summary"
SABDAB_PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def parse_pdb_heavy_atoms(pdb_text: str) -> Dict[str, List[dict]]:
    """
    Parse ATOM records from PDB text into per-chain residue lists with heavy-atom coordinates.
    Works without external dependencies so it runs in lightweight environments.
    """
    chains: Dict[str, Dict[Tuple[str, str], dict]] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        # Skip hydrogen atoms
        element = line[76:78].strip() if len(line) >= 78 else ""
        if element == "H" or atom_name.startswith("H"):
            continue

        alt_loc = line[16]
        if alt_loc not in (" ", "A"):
            continue

        res_name = line[17:20].strip()
        if res_name not in AA3_TO_1:
            continue

        chain_id = line[21]
        res_seq = line[22:26].strip()
        i_code = line[26].strip()
        res_key = (res_seq, i_code)

        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue

        chain_dict = chains.setdefault(chain_id, {})
        if res_key not in chain_dict:
            chain_dict[res_key] = {
                "aa": AA3_TO_1[res_name],
                "res_id": f"{res_seq}{i_code}",
                "coords": [],
                "ca": None,
            }
        chain_dict[res_key]["coords"].append([x, y, z])
        if atom_name == "CA":
            chain_dict[res_key]["ca"] = [x, y, z]

    result: Dict[str, List[dict]] = {}
    for cid, res_map in chains.items():
        residues = []
        for res in res_map.values():
            coords = np.asarray(res["coords"], dtype=np.float32)
            ca = res["ca"] if res["ca"] is not None else coords.mean(axis=0).tolist()
            residues.append({
                "aa": res["aa"],
                "res_id": res["res_id"],
                "coords": coords,
                "ca": [float(v) for v in ca],
            })
        if residues:
            result[cid] = residues
    return result


def compute_contact_labels(
    ag_residues: List[dict],
    ab_residues: List[dict],
    cutoff: float = 4.5,
) -> Tuple[List[int], List[int]]:
    """
    Compute binary Epitope (antigen) and Paratope (antibody) labels using
    heavy-atom minimum distance <= cutoff Angstroms.
    """
    if not ag_residues or not ab_residues:
        return [], []

    ag_atoms = np.vstack([r["coords"] for r in ag_residues])
    ab_atoms = np.vstack([r["coords"] for r in ab_residues])

    ag_res_idx = np.concatenate([
        np.full(len(r["coords"]), i, dtype=np.int32)
        for i, r in enumerate(ag_residues)
    ])
    ab_res_idx = np.concatenate([
        np.full(len(r["coords"]), i, dtype=np.int32)
        for i, r in enumerate(ab_residues)
    ])

    dists = cdist(ag_atoms, ab_atoms)
    contact_ag, contact_ab = np.where(dists <= cutoff)

    epitope = np.zeros(len(ag_residues), dtype=int)
    paratope = np.zeros(len(ab_residues), dtype=int)
    if len(contact_ag) > 0:
        epitope[np.unique(ag_res_idx[contact_ag])] = 1
        paratope[np.unique(ab_res_idx[contact_ab])] = 1

    return epitope.tolist(), paratope.tolist()


def infer_cdr_mask(seq: str, is_heavy: bool = True) -> List[int]:
    """
    Annotate framework (0) vs CDR1 (1), CDR2 (2), CDR3 (3) regions.
    Uses abnumber (IMGT) if installed, otherwise falls back to conserved Cys/Trp motif heuristics.
    """
    try:
        from abnumber import Chain  # type: ignore

        chain = Chain(seq, scheme="imgt")
        mask = []
        for pos, _ in chain:
            if pos.is_in_cdr():
                name = pos.get_region()
                if "1" in name:
                    mask.append(1)
                elif "2" in name:
                    mask.append(2)
                else:
                    mask.append(3)
            else:
                mask.append(0)
        if len(mask) == len(seq):
            return mask
    except Exception:
        pass

    # Lightweight IMGT-approximate fallback based on standard VH/VL positional spans
    n = len(seq)
    mask = [0] * n
    if is_heavy:
        spans = [(26, 38, 1), (55, 65, 2), (104, 117, 3)]
    else:
        spans = [(26, 38, 1), (55, 65, 2), (104, 115, 3)]
    for start, end, label in spans:
        for i in range(max(0, start - 1), min(n, end)):
            mask[i] = label
    return mask


def build_complex_record(
    complex_id: str,
    pdb_text: str,
    ag_chains: List[str],
    h_chain: str,
    l_chain: str,
    date: str = "",
    resolution: Optional[float] = None,
    cutoff: float = 4.5,
) -> Optional[dict]:
    """Extract sequences, CDR masks, and contact labels for one Ab-Ag complex."""
    parsed = parse_pdb_heavy_atoms(pdb_text)
    ag_res = []
    for cid in ag_chains:
        ag_res.extend(parsed.get(cid, []))

    h_res = parsed.get(h_chain, [])
    l_res = parsed.get(l_chain, [])
    ab_res = h_res + l_res

    if len(ag_res) < 15 or len(h_res) < 60:
        return None

    epitope, paratope = compute_contact_labels(ag_res, ab_res, cutoff=cutoff)
    if sum(epitope) == 0 or sum(paratope) == 0:
        return None

    ag_seq = "".join(r["aa"] for r in ag_res)
    h_seq = "".join(r["aa"] for r in h_res)
    l_seq = "".join(r["aa"] for r in l_res)
    cdr_mask = infer_cdr_mask(h_seq, is_heavy=True) + infer_cdr_mask(l_seq, is_heavy=False)

    return {
        "complex_id": complex_id,
        "date": date,
        "resolution": resolution,
        "ag_seq": ag_seq,
        "h_seq": h_seq,
        "l_seq": l_seq,
        "ab_seq": h_seq + l_seq,
        "cdr_mask": cdr_mask,
        "epitope_labels": epitope,
        "paratope_labels": paratope,
        "ag_ca": [r["ca"] for r in ag_res],
    }


def fetch_sabdab_summary(out_path: Path) -> pd.DataFrame:
    """Download or load cached SAbDab summary (CSV from SAbDab2 API or local TSV)."""
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline()
        sep = "\t" if "\t" in first_line else ","
        return pd.read_csv(out_path, sep=sep, low_memory=False)
    print(f"Downloading SAbDab summary from {SABDAB_SUMMARY_URL} ...")
    req = urllib.request.Request(SABDAB_SUMMARY_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        text = resp.read().decode("utf-8", errors="ignore")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    first_line = text.splitlines()[0] if text else ""
    sep = "\t" if "\t" in first_line else ","
    return pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)


def parse_local_sarscov2_benchmark(bench_dir: Path, cutoff: float = 4.5) -> List[dict]:
    """Parse local bcell_conformational_benchmark/SARS-CoV-2-nAbs.zip + List_nAbs_SARS-CoV-2.csv."""
    csv_path = bench_dir / "List_nAbs_SARS-CoV-2.csv"
    zip_path = bench_dir / "SARS-CoV-2-nAbs.zip"
    if not csv_path.exists() or not zip_path.exists():
        return []

    df = pd.read_csv(csv_path)
    records = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names_lower = {Path(n).stem.lower(): n for n in zf.namelist() if n.endswith(".pdb")}
        for _, row in df.iterrows():
            pdb_raw = str(row["PDBCode"]).strip()
            pdb_base = pdb_raw.split("_")[0].lower()
            if pdb_base not in names_lower:
                continue
            hl = str(row["HL"]).strip()
            if len(hl) < 2:
                continue
            ag_chain = str(row["Chain Spike"]).strip()
            pdb_text = zf.read(names_lower[pdb_base]).decode("utf-8", errors="ignore")
            rec = build_complex_record(
                complex_id=f"sarscov2_{pdb_raw}_{row['Antibody Type']}",
                pdb_text=pdb_text,
                ag_chains=[ag_chain],
                h_chain=hl[0],
                l_chain=hl[1],
                date="2020-2021",
                cutoff=cutoff,
            )
            if rec is not None:
                rec["antibody_name"] = str(row["Antibody Type"])
                records.append(rec)
    return records


def _pick_col(df: pd.DataFrame, candidates: List[str], required: bool = True) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"None of {candidates} found in SAbDab columns: {list(df.columns)}")
    return None


def main():
    parser = argparse.ArgumentParser(description="Curate Ab-Ag complexes for Epitope-Paratope Co-Prediction.")
    parser.add_argument("--out", type=Path, default=Path("research_ab_epitope/data/complexes.jsonl"))
    parser.add_argument("--sabdab_tsv", type=Path, default=Path("research_ab_epitope/data/sabdab_summary_all.tsv"))
    parser.add_argument("--local_bench", type=Path, default=Path("bcell_conformational_benchmark"))
    parser.add_argument("--max_sabdab", type=int, default=500, help="Max SAbDab PDBs to download (0 to skip)")
    parser.add_argument("--max_res", type=float, default=3.0, help="Max PDB resolution in Angstroms")
    parser.add_argument("--cutoff", type=float, default=4.5, help="Heavy-atom contact distance cutoff")
    args = parser.parse_args()

    records: List[dict] = []

    # 1. Local SARS-CoV-2 nAbs complexes (for benchmarking & Case Study)
    local_bench = args.local_bench
    if not local_bench.exists():
        local_bench = Path(__file__).resolve().parent / "bcell_conformational_benchmark"
    local_recs = parse_local_sarscov2_benchmark(local_bench, cutoff=args.cutoff)
    print(f"Parsed {len(local_recs)} complexes from local SARS-CoV-2 benchmark.")
    records.extend(local_recs)

    # 2. SAbDab complexes
    if args.max_sabdab > 0:
        df = fetch_sabdab_summary(args.sabdab_tsv)
        col_pdb = _pick_col(df, ["pdb", "pdb_id", "entry_id", "structure_id"])
        col_h = _pick_col(df, ["Hchain", "h_chain", "heavy_chain", "chain_heavy"])
        col_l = _pick_col(df, ["Lchain", "l_chain", "light_chain", "chain_light"])
        col_ag = _pick_col(df, ["antigen_chain", "ag_chain", "antigen_chains"])
        col_ag_type = _pick_col(df, ["antigen_type", "ag_type"], required=False)
        col_res = _pick_col(df, ["resolution", "res"], required=False)
        col_date = _pick_col(df, ["date", "release_date", "deposition_date"], required=False)

        if col_ag_type:
            df = df[df[col_ag_type].astype(str).str.contains("protein", case=False, na=False)]
        df = df[df[col_h].notna() & df[col_l].notna() & df[col_ag].notna()]
        if col_res:
            df["res_num"] = pd.to_numeric(df[col_res], errors="coerce")
            df = df[df["res_num"] <= args.max_res]
        else:
            df["res_num"] = np.nan
        df = df.drop_duplicates(subset=[col_pdb, col_h, col_l])

        pdb_cache = args.out.parent / "pdb_cache"
        pdb_cache.mkdir(parents=True, exist_ok=True)

        # Prefetch missing PDB files in parallel for speed when max_sabdab is large
        cand_ids = []
        seen_ids = set()
        for _, row in df.head(args.max_sabdab + 500).iterrows():
            pdb_raw = str(row[col_pdb]).strip().lower()
            pid = pdb_raw[-4:] if pdb_raw.startswith("pdb_") and len(pdb_raw) >= 8 else pdb_raw
            if pid not in seen_ids and not (pdb_cache / f"{pid}.pdb").exists():
                seen_ids.add(pid)
                cand_ids.append(pid)

        def _download_pdb(pid: str):
            pfile = pdb_cache / f"{pid}.pdb"
            if pfile.exists():
                return
            try:
                req = urllib.request.Request(SABDAB_PDB_URL.format(pdb_id=pid.upper()), headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    if r.status == 200:
                        pfile.write_text(r.read().decode("utf-8", errors="ignore"), encoding="utf-8")
            except Exception:
                pass

        if cand_ids:
            print(f"Prefetching {len(cand_ids)} PDB structures with 8 workers...")
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(_download_pdb, cand_ids))

        count = 0
        for _, row in df.iterrows():
            if count >= args.max_sabdab:
                break
            pdb_raw = str(row[col_pdb]).strip().lower()
            pdb_id = pdb_raw[-4:] if pdb_raw.startswith("pdb_") and len(pdb_raw) >= 8 else pdb_raw
            pdb_file = pdb_cache / f"{pdb_id}.pdb"
            if not pdb_file.exists():
                try:
                    req = urllib.request.Request(SABDAB_PDB_URL.format(pdb_id=pdb_id.upper()), headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=30) as r:
                        if r.status != 200:
                            continue
                        pdb_file.write_text(r.read().decode("utf-8", errors="ignore"), encoding="utf-8")
                except Exception:
                    continue
            pdb_text = pdb_file.read_text(encoding="utf-8", errors="ignore")
            ag_chains = [c.strip() for c in str(row[col_ag]).replace(",", "|").split("|") if c.strip()]
            h_ch = str(row[col_h]).strip()
            l_ch = str(row[col_l]).strip()
            rec = build_complex_record(
                complex_id=f"sabdab_{pdb_id}_{h_ch}{l_ch}",
                pdb_text=pdb_text,
                ag_chains=ag_chains,
                h_chain=h_ch,
                l_chain=l_ch,
                date=str(row.get(col_date, "")).replace("/", "-") if col_date else "",
                resolution=float(row["res_num"]) if pd.notna(row["res_num"]) else None,
                cutoff=args.cutoff,
            )
            if rec is not None:
                records.append(rec)
                count += 1
        print(f"Parsed {count} complexes from SAbDab.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    print(f"Saved total {len(records)} complexes to {args.out}")


if __name__ == "__main__":
    main()
