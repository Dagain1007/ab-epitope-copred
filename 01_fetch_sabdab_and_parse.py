"""
Phase 1a: Fetch SAbDab metadata, parse 3D PDB antibody-antigen complexes,
extract true Fv (VH/VL) variable domains + IMGT CDR regions, compute
antigen-only Shrake-Rupley RSA (unbound surface accessibility), C-beta
coordinates, and heavy-atom contact maps (<= 4.5 A) for Epitope, Paratope,
and Pairwise Residue-Residue Contacts.

Supports both SAbDab downloads and local bcell_conformational_benchmark
(SARS-CoV-2-nAbs.zip + List_nAbs_SARS-CoV-2.csv) with strict PDB deduplication.
"""

import argparse
import io
import json
import os
import re
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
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

# Tien et al. (2013) theoretical max ASA (Angstrom^2) for RSA normalization
MAX_ASA_TIEN = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

SARS2_KEYWORDS = ("sars-cov-2", "sars2", "sars_cov_2", "covid", "2019-ncov", "ncov-2019")


def _virtual_cb(n_coord, ca_coord, c_coord) -> List[float]:
    """Compute idealized virtual C-beta position from backbone N, CA, C (for Glycine/missing CB)."""
    if n_coord is None or ca_coord is None or c_coord is None:
        return list(ca_coord) if ca_coord is not None else [0.0, 0.0, 0.0]
    n = np.asarray(n_coord, dtype=np.float32)
    ca = np.asarray(ca_coord, dtype=np.float32)
    c = np.asarray(c_coord, dtype=np.float32)
    b = ca - n
    c_vec = c - ca
    a = np.cross(b, c_vec)
    cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c_vec + ca
    return [float(v) for v in cb]


def parse_pdb_heavy_atoms(pdb_text: str) -> Dict[str, List[dict]]:
    """
    Parse ATOM records from PDB text into per-chain residue lists with heavy-atom,
    C-alpha, and C-beta (or virtual C-beta) coordinates.
    """
    chains: Dict[str, Dict[Tuple[str, str], dict]] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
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
                "res_key": res_key,
                "chain_id": chain_id,
                "coords": [],
                "ca": None,
                "cb": None,
                "n": None,
                "c": None,
            }
        pt = [x, y, z]
        chain_dict[res_key]["coords"].append(pt)
        if atom_name == "CA":
            chain_dict[res_key]["ca"] = pt
        elif atom_name == "CB":
            chain_dict[res_key]["cb"] = pt
        elif atom_name == "N":
            chain_dict[res_key]["n"] = pt
        elif atom_name == "C":
            chain_dict[res_key]["c"] = pt

    result: Dict[str, List[dict]] = {}
    for cid, res_map in chains.items():
        residues = []
        for res in res_map.values():
            coords = np.asarray(res["coords"], dtype=np.float32)
            ca = res["ca"] if res["ca"] is not None else coords.mean(axis=0).tolist()
            cb = res["cb"] if res["cb"] is not None else _virtual_cb(res["n"], ca, res["c"])
            residues.append({
                "aa": res["aa"],
                "res_id": res["res_id"],
                "res_key": res["res_key"],
                "chain_id": cid,
                "coords": coords,
                "ca": [float(v) for v in ca],
                "cb": [float(v) for v in cb],
            })
        if residues:
            result[cid] = residues
    return result


def compute_antigen_rsa(pdb_text: str, ag_chains: List[str], ag_residues: List[dict]) -> List[float]:
    """
    Compute unbound (antigen-only, excluding antibody chains!) Relative Solvent
    Accessibility (RSA) via Bio.PDB.SASA.ShrakeRupley normalized by Tien et al. (2013).
    Never computes SASA on the bound complex to prevent interface burial leakage.
    Falls back to C-alpha 12A neighbor density if BioPython SASA is unavailable.
    """
    n = len(ag_residues)
    if n == 0:
        return []

    try:
        from Bio.PDB import PDBParser
        from Bio.PDB.SASA import ShrakeRupley

        ag_chain_set = set(ag_chains)
        ag_lines = [
            line for line in pdb_text.splitlines()
            if line.startswith("ATOM  ") and len(line) > 21 and line[21] in ag_chain_set
        ]
        if ag_lines:
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure("ag", io.StringIO("\n".join(ag_lines) + "\nEND\n"))
            model = next(structure.get_models())
            sr = ShrakeRupley(n_points=25)
            sr.compute(model, level="R")

            sasa_map: Dict[Tuple[str, str, str], float] = {}
            for chain in model:
                for residue in chain:
                    hetflag, resseq, icode = residue.get_id()
                    if hetflag != " ":
                        continue
                    key = (chain.id, str(resseq).strip(), str(icode).strip())
                    sasa_map[key] = float(getattr(residue, "sasa", 0.0))

            rsa_list = []
            for r in ag_residues:
                rseq, ic = r["res_key"]
                sasa = sasa_map.get((r["chain_id"], rseq, ic), None)
                if sasa is None:
                    rsa_list.append(0.0)
                else:
                    max_asa = MAX_ASA_TIEN.get(r["aa"], 200.0)
                    rsa_list.append(round(float(min(1.5, sasa / max_asa)), 3))
            if any(v > 0.0 for v in rsa_list):
                return rsa_list
    except Exception:
        pass

    # Fallback: C-alpha 12A neighbor density proxy
    ca = np.asarray([r["ca"] for r in ag_residues], dtype=np.float32)
    dmat = cdist(ca, ca)
    n12 = ((dmat <= 12.0).sum(axis=1) - 1).clip(min=0)
    rsa_proxy = np.clip((26.0 - n12) / 22.0, 0.0, 1.0)
    return [round(float(v), 3) for v in rsa_proxy]


def compute_contact_labels(
    ag_residues: List[dict],
    ab_residues: List[dict],
    cutoff: float = 4.5,
) -> Tuple[List[int], List[int], List[List[int]]]:
    """
    Compute binary Epitope (antigen), Paratope (antibody), and pairwise residue
    contact indices [[ag_i, ab_j], ...] using heavy-atom minimum distance <= cutoff A.
    """
    if not ag_residues or not ab_residues:
        return [], [], []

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
    contact_pairs: List[List[int]] = []
    if len(contact_ag) > 0:
        ag_hits = ag_res_idx[contact_ag]
        ab_hits = ab_res_idx[contact_ab]
        epitope[np.unique(ag_hits)] = 1
        paratope[np.unique(ab_hits)] = 1
        pair_set = sorted({(int(i), int(j)) for i, j in zip(ag_hits, ab_hits)})
        contact_pairs = [[i, j] for i, j in pair_set]

    return epitope.tolist(), paratope.tolist(), contact_pairs


def extract_fv_and_cdr(residues: List[dict], is_heavy: bool = True) -> Tuple[List[dict], List[int]]:
    """
    Extract strictly the Fv variable domain (VH or VL, excluding CH1/CL constant domains)
    and annotate Framework (0) vs CDR1 (1), CDR2 (2), CDR3 (3) according to IMGT.

    Strategy:
      1. abnumber (ANARCI IMGT) if installed.
      2. Conserved antibody disulfide/J-motif anchored Fv & IMGT-aligned CDR extractor
         (anchors on Cys23, Trp41, Cys104, and WGxG/FGxG J-region).
      3. Safe length-capped IMGT fallback if motifs are truncated.
    """
    seq = "".join(r["aa"] for r in residues)
    n = len(seq)
    if n == 0:
        return [], []

    # 1. Try abnumber (exact IMGT numbering & Fv slicing)
    try:
        from abnumber import Chain  # type: ignore

        chain = Chain(seq, scheme="imgt")
        fv_seq = chain.seq
        start_idx = seq.find(fv_seq)
        if start_idx != -1 and len(fv_seq) >= 60:
            fv_res = residues[start_idx : start_idx + len(fv_seq)]
            mask = []
            for pos, _ in chain:
                if pos.is_in_cdr():
                    rname = pos.get_region()
                    if "1" in rname:
                        mask.append(1)
                    elif "2" in rname:
                        mask.append(2)
                    else:
                        mask.append(3)
                else:
                    mask.append(0)
            if len(mask) == len(fv_res):
                return fv_res, mask
    except Exception:
        pass

    # 2. Motif-anchored Fv slicing & CDR annotation
    # Conserved J-region motif: WGxG (heavy) or FGxG / WGxG (light)
    j_pattern = r"WG.G" if is_heavy else r"[FW]G.G"
    cys2_pattern = r"[YFWL][YFHWC]C" if is_heavy else r"[YFW][YFC]C"

    # Search Cys2 in expected VH (75..112) or VL (70..105) window
    c2_lo, c2_hi = (70, min(n, 118)) if is_heavy else (65, min(n, 108))
    cys2_pos = None
    j_pos = None
    for m_j in re.finditer(j_pattern, seq[c2_lo : min(n, 145)]):
        cand_j = c2_lo + m_j.start()
        # Look for Cys2 4..32 aa upstream of J-motif
        win_lo = max(55, cand_j - 34)
        win_hi = max(win_lo, cand_j - 4)
        c2_matches = list(re.finditer(cys2_pattern, seq[win_lo:win_hi]))
        if c2_matches:
            cys2_pos = win_lo + c2_matches[-1].end() - 1
            j_pos = cand_j
            break
        # Single Cys fallback upstream
        c_idx = seq.rfind("C", win_lo, win_hi)
        if c_idx != -1:
            cys2_pos = c_idx
            j_pos = cand_j
            break

    if cys2_pos is not None and j_pos is not None:
        fv_end = min(n, j_pos + (11 if is_heavy else 10))
        fv_res = residues[:fv_end]
        fv_seq = seq[:fv_end]
        m_len = len(fv_res)
        mask = [0] * m_len

        # Locate Cys1 around pos 15..30
        cys1_pos = fv_seq.find("C", 15, min(32, m_len))
        if cys1_pos == -1:
            cys1_pos = 21 if is_heavy else 22

        # Locate conserved Trp around Cys1 + 10..22
        trp_pos = fv_seq.find("W", cys1_pos + 10, min(cys1_pos + 24, m_len))
        if trp_pos == -1:
            trp_pos = min(m_len - 1, cys1_pos + 14)

        # IMGT CDR spans relative to conserved anchors
        cdr1_s, cdr1_e = cys1_pos + 4, max(cys1_pos + 6, trp_pos - 2)
        cdr2_s = trp_pos + 14
        cdr2_e = min(cys2_pos - 14, cdr2_s + (10 if is_heavy else 8))
        cdr3_s, cdr3_e = cys2_pos + 1, j_pos

        for i in range(max(0, cdr1_s), min(m_len, cdr1_e)):
            mask[i] = 1
        for i in range(max(0, cdr2_s), min(m_len, cdr2_e)):
            mask[i] = 2
        for i in range(max(0, cdr3_s), min(m_len, cdr3_e)):
            mask[i] = 3
        return fv_res, mask

    # 3. Safe length-capped IMGT fallback (excludes CH1/CL constant domains)
    fv_cap = min(n, 128 if is_heavy else 115)
    fv_res = residues[:fv_cap]
    mask = [0] * fv_cap
    spans = [(26, 38, 1), (55, 65, 2), (104, 117, 3)] if is_heavy else [(26, 38, 1), (55, 65, 2), (104, 115, 3)]
    for start, end, label in spans:
        for i in range(max(0, start - 1), min(fv_cap, end)):
            mask[i] = label
    return fv_res, mask


def infer_cdr_mask(seq: str, is_heavy: bool = True) -> List[int]:
    """Backward-compatible wrapper returning CDR mask for an already-sliced Fv sequence."""
    dummy_res = [{"aa": aa} for aa in seq]
    fv_res, mask = extract_fv_and_cdr(dummy_res, is_heavy=is_heavy)
    if len(mask) < len(seq):
        mask = mask + [0] * (len(seq) - len(mask))
    return mask[: len(seq)]


def build_complex_record(
    complex_id: str,
    pdb_text: str,
    ag_chains: List[str],
    h_chain: str,
    l_chain: str,
    pdb_id: str = "",
    date: str = "",
    resolution: Optional[float] = None,
    cutoff: float = 4.5,
    is_sarscov2: bool = False,
) -> Optional[dict]:
    """Extract antigen/Fv sequences, IMGT CDR masks, RSA, C-beta, and contact maps."""
    parsed = parse_pdb_heavy_atoms(pdb_text)
    ag_res = []
    for cid in ag_chains:
        ag_res.extend(parsed.get(cid, []))

    h_res_raw = parsed.get(h_chain, [])
    l_res_raw = parsed.get(l_chain, [])

    if len(ag_res) < 15 or len(h_res_raw) < 60:
        return None

    # Trim strictly to Fv (VH + VL), removing CH1/CL constant domains
    h_res, h_cdr = extract_fv_and_cdr(h_res_raw, is_heavy=True)
    l_res, l_cdr = extract_fv_and_cdr(l_res_raw, is_heavy=False) if len(l_res_raw) >= 50 else ([], [])
    ab_res = h_res + l_res
    cdr_mask = h_cdr + l_cdr

    if len(h_res) < 60 or len(ab_res) < 60:
        return None

    epitope, paratope, contact_pairs = compute_contact_labels(ag_res, ab_res, cutoff=cutoff)
    if sum(epitope) == 0 or sum(paratope) == 0 or len(contact_pairs) == 0:
        return None

    ag_rsa = compute_antigen_rsa(pdb_text, ag_chains, ag_res)
    ag_seq = "".join(r["aa"] for r in ag_res)
    h_seq = "".join(r["aa"] for r in h_res)
    l_seq = "".join(r["aa"] for r in l_res)

    return {
        "complex_id": complex_id,
        "pdb_id": pdb_id.lower() if pdb_id else complex_id.split("_")[1].lower()[:4],
        "date": date,
        "resolution": resolution,
        "is_sarscov2": bool(is_sarscov2),
        "ag_seq": ag_seq,
        "h_seq": h_seq,
        "l_seq": l_seq,
        "ab_seq": h_seq + l_seq,
        "cdr_mask": cdr_mask,
        "epitope_labels": epitope,
        "paratope_labels": paratope,
        "contact_pairs": contact_pairs,
        "ag_ca": [r["ca"] for r in ag_res],
        "ag_cb": [r["cb"] for r in ag_res],
        "ag_rsa": ag_rsa,
    }


def fetch_sabdab_summary(out_path: Path) -> pd.DataFrame:
    """Download or load cached SAbDab summary (auto-detects comma vs tab delimiter)."""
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
    seen_keys: Set[Tuple[str, str, str]] = set()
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
            dedup_key = (pdb_base, hl[0], hl[1])
            if dedup_key in seen_keys:
                continue
            ag_chain = str(row["Chain Spike"]).strip()
            pdb_text = zf.read(names_lower[pdb_base]).decode("utf-8", errors="ignore")
            rec = build_complex_record(
                complex_id=f"sarscov2_{pdb_raw}_{row['Antibody Type']}",
                pdb_text=pdb_text,
                ag_chains=[ag_chain],
                h_chain=hl[0],
                l_chain=hl[1],
                pdb_id=pdb_base,
                date="2020-12-01",
                cutoff=cutoff,
                is_sarscov2=True,
            )
            if rec is not None:
                seen_keys.add(dedup_key)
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


def _row_is_sarscov2(row: pd.Series, meta_cols: List[str]) -> bool:
    blob = " ".join(str(row.get(c, "")) for c in meta_cols if c).lower()
    return any(kw in blob for kw in SARS2_KEYWORDS)


def _parse_sabdab_task(task: Tuple[str, str, List[str], str, str, str, Optional[float], float, bool]) -> Optional[dict]:
    pdb_file_str, pdb_id, ag_chains, h_ch, l_ch, date_str, res_val, cutoff, is_sars = task
    pdb_file = Path(pdb_file_str)
    if not pdb_file.exists():
        return None
    pdb_text = pdb_file.read_text(encoding="utf-8", errors="ignore")
    return build_complex_record(
        complex_id=f"sabdab_{pdb_id}_{h_ch}{l_ch}",
        pdb_text=pdb_text,
        ag_chains=ag_chains,
        h_chain=h_ch,
        l_chain=l_ch,
        pdb_id=pdb_id,
        date=date_str,
        resolution=res_val,
        cutoff=cutoff,
        is_sarscov2=is_sars,
    )


def main():
    parser = argparse.ArgumentParser(description="Curate Fv Ab-Ag complexes for Tri-Task Epitope-Paratope Co-Prediction.")
    parser.add_argument("--out", type=Path, default=Path("research_ab_epitope/data/complexes.jsonl"))
    parser.add_argument("--sabdab_tsv", type=Path, default=Path("research_ab_epitope/data/sabdab_summary_all.tsv"))
    parser.add_argument("--local_bench", type=Path, default=Path("bcell_conformational_benchmark"))
    parser.add_argument("--max_sabdab", type=int, default=4000, help="Max SAbDab PDBs to parse (0 to skip)")
    parser.add_argument("--max_res", type=float, default=3.0, help="Max PDB resolution in Angstroms")
    parser.add_argument("--cutoff", type=float, default=4.5, help="Heavy-atom contact distance cutoff")
    args = parser.parse_args()

    records: List[dict] = []
    seen_pdbs: Set[str] = set()
    seen_complex_keys: Set[Tuple[str, str, str]] = set()

    # 1. Local SARS-CoV-2 nAbs complexes (strictly flagged is_sarscov2=True)
    local_bench = args.local_bench
    if not local_bench.exists():
        local_bench = Path(__file__).resolve().parent / "bcell_conformational_benchmark"
    local_recs = parse_local_sarscov2_benchmark(local_bench, cutoff=args.cutoff)
    for rec in local_recs:
        seen_pdbs.add(rec["pdb_id"])
        records.append(rec)
    print(f"Parsed {len(local_recs)} complexes from local SARS-CoV-2 benchmark ({len(seen_pdbs)} unique PDBs).")

    # 2. SAbDab complexes (strictly deduplicated against local SARS-CoV-2 PDBs)
    if args.max_sabdab > 0:
        df = fetch_sabdab_summary(args.sabdab_tsv)
        col_pdb = _pick_col(df, ["pdb", "pdb_id", "entry_id", "structure_id"])
        col_h = _pick_col(df, ["Hchain", "h_chain", "heavy_chain", "chain_heavy"])
        col_l = _pick_col(df, ["Lchain", "l_chain", "light_chain", "chain_light"])
        col_ag = _pick_col(df, ["antigen_chain", "ag_chain", "antigen_chains"])
        col_ag_type = _pick_col(df, ["antigen_type", "ag_type"], required=False)
        col_res = _pick_col(df, ["resolution", "res"], required=False)
        col_date = _pick_col(df, ["date", "release_date", "deposition_date"], required=False)
        meta_cols = [
            c for c in [
                _pick_col(df, ["antigen_name", "ag_name"], required=False),
                _pick_col(df, ["antigen_species", "ag_species"], required=False),
                _pick_col(df, ["compound", "title", "description"], required=False),
            ]
            if c is not None
        ]

        if col_ag_type:
            df = df[df[col_ag_type].astype(str).str.contains("protein", case=False, na=False)]
        df = df[df[col_h].notna() & df[col_l].notna() & df[col_ag].notna()]
        if col_res:
            df["res_num"] = pd.to_numeric(df[col_res], errors="coerce")
            df = df[df["res_num"] <= args.max_res]
        else:
            df["res_num"] = np.nan

        # Normalize 4-char PDB IDs and deduplicate strictly by (pdb_id, H, L)
        def _norm_pid(raw):
            s = str(raw).strip().lower()
            return s[-4:] if s.startswith("pdb_") and len(s) >= 8 else s[:4]

        df = df.copy()
        df["_pid"] = df[col_pdb].map(_norm_pid)
        df = df[~df["_pid"].isin(seen_pdbs)]
        df = df.drop_duplicates(subset=["_pid", col_h, col_l])

        pdb_cache = args.out.parent / "pdb_cache"
        pdb_cache.mkdir(parents=True, exist_ok=True)

        # Prefetch missing PDB files in parallel
        cand_ids = []
        prefetch_seen: Set[str] = set()
        for pid in df["_pid"].head(args.max_sabdab + 800):
            if pid not in prefetch_seen and not (pdb_cache / f"{pid}.pdb").exists():
                prefetch_seen.add(pid)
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
            print(f"Prefetching {len(cand_ids)} PDB structures with 12 workers...")
            with ThreadPoolExecutor(max_workers=12) as pool:
                list(pool.map(_download_pdb, cand_ids))

        tasks = []
        for _, row in df.head(args.max_sabdab + 800).iterrows():
            pdb_id = row["_pid"]
            h_ch = str(row[col_h]).strip()
            l_ch = str(row[col_l]).strip()
            ckey = (pdb_id, h_ch, l_ch)
            if ckey in seen_complex_keys:
                continue
            pdb_file = pdb_cache / f"{pdb_id}.pdb"
            if not pdb_file.exists():
                continue
            seen_complex_keys.add(ckey)
            ag_chains = [c.strip() for c in str(row[col_ag]).replace(",", "|").split("|") if c.strip()]
            date_str = str(row.get(col_date, "")).replace("/", "-")[:10] if col_date else ""
            res_val = float(row["res_num"]) if pd.notna(row["res_num"]) else None
            tasks.append((str(pdb_file), pdb_id, ag_chains, h_ch, l_ch, date_str, res_val, args.cutoff, _row_is_sarscov2(row, meta_cols)))

        n_workers = max(1, min(4, os.cpu_count() or 2))
        print(f"Parsing {len(tasks)} candidate SAbDab complexes (target={args.max_sabdab}) across {n_workers} CPU workers...")
        count = 0
        sars2_sabdab = 0
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for rec in pool.map(_parse_sabdab_task, tasks, chunksize=8):
                if rec is not None:
                    records.append(rec)
                    count += 1
                    if rec.get("is_sarscov2"):
                        sars2_sabdab += 1
                    if count >= args.max_sabdab:
                        break
        print(f"Parsed {count} deduplicated complexes from SAbDab ({sars2_sabdab} flagged SARS-CoV-2).")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    h_lens = [len(r["h_seq"]) for r in records]
    l_lens = [len(r["l_seq"]) for r in records if r["l_seq"]]
    print(
        f"Saved total {len(records)} Fv complexes to {args.out} | "
        f"VH len median={np.median(h_lens):.0f} (max={max(h_lens)}), "
        f"VL len median={np.median(l_lens) if l_lens else 0:.0f} (max={max(l_lens) if l_lens else 0})"
    )


if __name__ == "__main__":
    main()
