"""Unit tests for Phase 1-4 data curation, Fv slicing, anti-leakage splits, and 10D 3D features."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fetch_mod = _load("fetch_mod", "01_fetch_sabdab_and_parse.py")
split_mod = _load("split_mod", "02_cluster_and_split.py")


class TestRigorousPipeline(unittest.TestCase):
    def test_contact_map_and_pairs_4_5A(self):
        ag = [
            {"aa": "A", "coords": np.array([[0.0, 0.0, 0.0]]), "ca": [0.0, 0.0, 0.0]},
            {"aa": "G", "coords": np.array([[10.0, 0.0, 0.0]]), "ca": [10.0, 0.0, 0.0]},
        ]
        ab = [
            {"aa": "Y", "coords": np.array([[0.0, 4.0, 0.0]]), "ca": [0.0, 4.0, 0.0]},
            {"aa": "W", "coords": np.array([[0.0, 9.0, 0.0]]), "ca": [0.0, 9.0, 0.0]},
        ]
        ep, pa, pairs = fetch_mod.compute_contact_labels(ag, ab, cutoff=4.5)
        self.assertEqual(ep, [1, 0])
        self.assertEqual(pa, [1, 0])
        self.assertEqual(pairs, [[0, 0]])

    def test_fv_slicing_removes_constant_domain(self):
        # Synthetic VH (~120 aa) + CH1 tail (100 aa)
        vh = (
            "QVQLVQSGAEVKKPGASVKVS"  # 21
            "C"                      # Cys1 (idx 21)
            "KASGYTFTSYYMH"          # 13
            "W"                      # Trp (idx 35)
            "VRQAPGQGLEWMGIINPSGGSTSYAQKFQGRVTMTRDTSTSTVYMELSSLRSEDTAV"
            "YYC"                    # Cys2
            "ARDRGYYYMDV"            # CDR3
            "WGQG"                   # J-motif
            "TTVTVSS"                # end of VH
        )
        ch1 = "ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKV"
        full_res = [{"aa": aa} for aa in (vh + ch1)]
        fv_res, mask = fetch_mod.extract_fv_and_cdr(full_res, is_heavy=True)
        self.assertEqual(len(fv_res), len(vh))
        self.assertEqual(len(mask), len(vh))
        self.assertIn(1, mask)
        self.assertIn(2, mask)
        self.assertIn(3, mask)

    def test_local_sarscov2_parser_fv_rsa_and_pairs(self):
        bench = ROOT / "bcell_conformational_benchmark"
        if not bench.exists():
            bench = ROOT.parent / "bcell_conformational_benchmark"
        recs = fetch_mod.parse_local_sarscov2_benchmark(bench)
        self.assertGreater(len(recs), 10)
        sample = recs[0]
        self.assertTrue(sample["is_sarscov2"])
        self.assertLessEqual(len(sample["h_seq"]), 136)
        self.assertLessEqual(len(sample["l_seq"]), 136)
        self.assertEqual(len(sample["ag_seq"]), len(sample["epitope_labels"]))
        self.assertEqual(len(sample["ag_seq"]), len(sample["ag_rsa"]))
        self.assertEqual(len(sample["ag_seq"]), len(sample["ag_cb"]))
        self.assertEqual(len(sample["ab_seq"]), len(sample["paratope_labels"]))
        self.assertGreater(len(sample["contact_pairs"]), 0)

    def test_strict_anti_leakage_and_sarscov2_holdout(self):
        rng = np.random.default_rng(7)
        aas = list("ACDEFGHIKLMNPQRSTVWY")
        records = []
        # 24 diverse non-SARS complexes + 4 SARS-CoV-2 complexes + 4 post-2023 complexes
        for i in range(24):
            ag = "".join(rng.choice(aas, size=60))
            ab = "".join(rng.choice(aas, size=90))
            records.append({
                "complex_id": f"sabdab_p{i:03d}_HL",
                "pdb_id": f"p{i:03d}",
                "date": "2022-01-15",
                "is_sarscov2": False,
                "ag_seq": ag,
                "ab_seq": ab,
            })
        sars_ag = "".join(rng.choice(aas, size=80))
        for j in range(4):
            records.append({
                "complex_id": f"sarscov2_s{j:03d}_HL",
                "pdb_id": f"s{j:03d}",
                "date": "2020-12-01",
                "is_sarscov2": True,
                "ag_seq": sars_ag,
                "ab_seq": "".join(rng.choice(aas, size=90)),
            })
        for k in range(4):
            records.append({
                "complex_id": f"sabdab_t{k:03d}_HL",
                "pdb_id": f"t{k:03d}",
                "date": "2024-03-10",
                "is_sarscov2": False,
                "ag_seq": "".join(rng.choice(aas, size=60)),
                "ab_seq": "".join(rng.choice(aas, size=90)),
            })

        splits, audit = split_mod.split_complexes(records, ag_seq_id=0.30, ab_seq_id=0.70, holdout_sarscov2=True, seed=42)
        self.assertEqual(len(splits["test_sarscov2_holdout"]), 4)
        self.assertEqual(len(splits["test_time_split"]), 4)
        for check, val in audit["leakage_checks"].items():
            self.assertEqual(val, 0, f"Leakage in {check}")

    def test_10d_surface_features(self):
        src = (ROOT / "03_extract_embeddings.py").read_text(encoding="utf-8")
        # Extract pure numpy/scipy function without requiring torch
        ns = {"np": np, "Optional": __import__("typing").Optional, "cdist": __import__("scipy.spatial.distance", fromlist=["cdist"]).cdist}
        fn_start = src.index("def compute_3d_surface_features")
        fn_end = src.index("def load_plm")
        exec(src[fn_start:fn_end], ns)
        ca = np.array([[float(i * 3.8), float((i % 3) * 2.0), float((i % 5) * 1.5)] for i in range(25)], dtype=np.float32)
        cb = ca + np.array([0.0, 1.5, 0.0], dtype=np.float32)
        rsa = np.linspace(0.0, 1.0, 25, dtype=np.float32)
        feats = ns["compute_3d_surface_features"](ca, ag_cb=cb, ag_rsa=rsa)
        self.assertEqual(feats.shape, (25, 10))
        self.assertEqual(feats.dtype, np.float16)
        self.assertTrue(np.isfinite(feats).all())


if __name__ == "__main__":
    unittest.main()
