"""Preserve the benchmark's atom, branch and fragment order across graph changes."""

import json
from pathlib import Path

import pytest
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "benchmark").is_dir() and (ROOT / "PKG-INFO").is_file():
    pytest.skip("an sdist has no benchmark/", allow_module_level=True)

from benchmark.utils.utils import TopologyBuilder  # noqa: E402

# Captured before replacing the graph implementation. The branched ring distinguishes
# node and neighbor order from global bond insertion order. For disconnected inputs
# PDBQT visits the root component while SDF metadata covers all fragments.
CASES = json.loads((ROOT / "tests/data/benchmark_topology.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize(
    "case", ["rigid", "single_bond", "linear", "branched_root_tie", "branched_ring_root", "ring", "disconnected"]
)
def test_topology_serialization(case, tmp_path):
    expected = CASES[case]
    mol = Chem.AddHs(Chem.MolFromSmiles(expected["smiles"]))
    mol.SetProp("_Name", case)
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(True)
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (i * 0.75, (i % 3) * 0.5, (i % 5) * -0.25))
    mol.AddConformer(conf)

    builder = TopologyBuilder(mol)
    builder.build_molecular_graph()
    builder.write_pdbqt_file(tmp_path / "ligand.pdbqt")
    builder.write_sdf_file(tmp_path / "ligand.sdf")
    builder.write_constraint_bpf_file(tmp_path / "ligand.bpf")

    assert list(builder.get_sdf_torsion_tree_info()) == expected["metadata"]
    for ext in ("pdbqt", "sdf", "bpf"):
        assert (tmp_path / f"ligand.{ext}").read_bytes() == expected[ext].encode()
