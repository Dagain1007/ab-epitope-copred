"""
Automated unit & data-integrity tests for Phase 1 (runs in lightweight local .venv).
"""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec_01 = importlib.util.spec_from_file_location("mod01", ROOT / "01_fetch_sabdab_and_parse.py")
mod01 = importlib.util.module_from_spec(spec_01)
spec_01.loader.exec_module(mod01)

spec_02 = importlib.util.spec_from_file_location("mod02", ROOT / "02_cluster_and_split.py")
mod02 = importlib.util.module_from_spec(spec_02)
spec_02.loader.exec_module(mod02)


class TestDataPipeline(unittest.TestCase):
    def test_contact_map_4_5A(self):
        ag_res = [
            {"aa": "A", "res_id": "1", "coords": [[0.0, 0.0, 0.0]], "ca": [0.0, 0.0, 0.0]},
            {"aa": "G", "res_id": "2", "coords": [[10.0, 0.0, 0.0]], "ca": [10.0, 0.0, 0.0]},
        ]
        ab_res = [
            {"aa": "Y", "res_id": "50", "coords": [[3.0, 0.0, 0.0]], "ca": [3.0, 0.0, 0.0]},
            {"aa": "W", "res_id": "51", "coords": [[20.0, 0.0, 0.0]], "ca": [20.0, 0.0, 0.0]},
        ]
        import numpy as np
        for r in ag_res + ab_res:
            r["coords"] = np.asarray(r["coords"], dtype=np.float32)
        ep, pa = mod01.compute_contact_labels(ag_res, ab_res, cutoff=4.5)
        self.assertEqual(ep, [1, 0])
        self.assertEqual(pa, [1, 0])

    def test_no_cluster_leakage(self):
        # Create 20 synthetic complexes across distinct antigen and antibody sequences
        records = []
        aas = "ACDEFGHIKLMNPQRSTVWY"
        for i in range(20):
            ag_seq = "".join(aas[(i * 3 + j) % 20] for j in range(30))
            ab_seq = "".join(aas[(i * 7 + j) % 20] for j in range(25))
            records.append({
                "complex_id": f"c_{i}",
                "date": "2024-01-10" if i == 19 else "2021-05-01",
                "ag_seq": ag_seq,
                "ab_seq": ab_seq,
            })
        splits = mod02.split_complexes(records, ag_threshold=0.5, ab_threshold=0.5, time_cutoff="2023-06-01")
        self.assertEqual(len(splits["test_time_split"]), 1)

        train_ag = {r["ag_cluster"] for r in splits["train"]}
        train_ab = {r["ab_cluster"] for r in splits["train"]}
        both_ag = {r["ag_cluster"] for r in splits["test_both_unseen"]}
        both_ab = {r["ab_cluster"] for r in splits["test_both_unseen"]}
        self.assertTrue(train_ag.isdisjoint(both_ag))
        self.assertTrue(train_ab.isdisjoint(both_ab))

    def test_local_sarscov2_parser(self):
        bench_dir = ROOT.parent / "bcell_conformational_benchmark"
        if not (bench_dir / "List_nAbs_SARS-CoV-2.csv").exists():
            self.skipTest("Local SARS-CoV-2 benchmark not present")
        recs = mod01.parse_local_sarscov2_benchmark(bench_dir, cutoff=4.5)
        self.assertGreater(len(recs), 0)
        first = recs[0]
        self.assertEqual(len(first["ag_seq"]), len(first["epitope_labels"]))
        self.assertEqual(len(first["ab_seq"]), len(first["paratope_labels"]))
        self.assertGreater(sum(first["epitope_labels"]), 0)
        self.assertGreater(sum(first["paratope_labels"]), 0)

    def test_3d_surface_features(self):
        # Pure-numpy test replicating buried core vs exposed surface residue geometry
        import numpy as np
        from scipy.spatial.distance import cdist
        # Core at (0,0,0) surrounded by 6 neighbors at distance 5A; surface tip at (20,0,0)
        coords = np.array([
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0], [-5.0, 0.0, 0.0],
            [0.0, 5.0, 0.0], [0.0, -5.0, 0.0],
            [0.0, 0.0, 5.0], [0.0, 0.0, -5.0],
            [20.0, 0.0, 0.0],
        ], dtype=np.float32)
        dmat = cdist(coords, coords)
        n8 = ((dmat <= 8.0).sum(axis=1) - 1)
        # Core residue (idx 0) has 6 neighbors within 8A; exposed tip (idx 7) has 0
        self.assertGreater(n8[0], n8[7])


if __name__ == "__main__":
    unittest.main()
