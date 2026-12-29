"""Exercise the four legacy summary writers without a GPU, conversion, or docking."""
import csv
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class CoverageTest(unittest.TestCase):
    def test_denominators(self):
        for dataset in ("astex", "dockgen", "pdbbind", "posebuster"):
            script = Path(__file__).parent / dataset / "main.py"
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as folder:
                with patch.object(sys, "argv", [str(script)]):
                    harness = runpy.run_path(str(script))
                process = harness["process_testset"]
                save = harness["save_results_to_csv"]
                source = Path(folder) / "ids"
                source.write_text("a\nb\nc\nd\n")
                output = Path(folder) / "results.csv"

                def example(pid):
                    scores = {"a": [1.0, 3.0], "b": [2.1], "c": []}
                    return [("pose", "reference", pid, v) for v in scores[pid]]

                with patch.dict(process.__globals__, process_single_pdb_id=example):
                    targets, results = process(source, limit=3)
                self.assertEqual(targets, ["a", "b", "c"])
                save(results, str(output), targets)
                before = output.read_text()
                with output.open(newline="") as f:
                    summary = list(csv.reader(f))[-1]
                self.assertEqual(len(summary), 4)
                self.assertEqual(summary[0], "Summary")
                report = json.loads(summary[-1])
                self.assertEqual(report["Best RMSD <= 2 (%)"], "1 (50.0%)")
                coverage = report["Target coverage"]
                self.assertEqual(coverage["planned"], 3)
                self.assertEqual(coverage["with_finite_rmsd"], 2)
                self.assertEqual(coverage["without_finite_rmsd"], ["c"])
                self.assertAlmostEqual(coverage["best_le_2_pct_of_planned"], 100 / 3)
                with self.assertRaisesRegex(ValueError, "no RMSD results"):
                    save([], str(output), targets)
                self.assertEqual(output.read_text(), before)
