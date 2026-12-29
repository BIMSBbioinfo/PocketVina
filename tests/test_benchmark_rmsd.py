"""Regression tests for the benchmark pose metric."""

from pathlib import Path

import pytest
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "benchmark").is_dir() and (ROOT / "PKG-INFO").is_file():
    pytest.skip("an sdist has no benchmark/", allow_module_level=True)

from benchmark.utils import rmsd  # noqa: E402


def _sdf(path, smiles, positions):
    mol = Chem.MolFromSmiles(smiles)
    assert mol.GetNumAtoms() == len(positions)
    conf = Chem.Conformer(len(positions))
    for i, xyz in enumerate(positions):
        conf.SetAtomPosition(i, xyz)
    mol.AddConformer(conf)
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    return str(path)


def test_rmsd_keeps_translation_and_ignores_hydrogens_and_atom_order(tmp_path):
    ref = _sdf(tmp_path / "ref.sdf", "CO", [(0, 0, 0), (1, 0, 0)])
    cand = _sdf(tmp_path / "cand.sdf", "[2H]OC", [(9, 8, 7), (4, 4, 0), (3, 4, 0)])
    assert rmsd.compute_symmetry_rmsd(ref, cand, "unused") == (5.0, None, None)


def test_rotation_is_not_fitted(tmp_path):
    ref = _sdf(tmp_path / "ref.sdf", "CO", [(-1, 0, 0), (1, 0, 0)])
    cand = _sdf(tmp_path / "cand.sdf", "CO", [(0, -1, 0), (0, 1, 0)])
    assert rmsd.symmetry_rmsd(ref, cand) == pytest.approx(2**0.5)


def test_symmetry_ignores_bond_order_and_charge(tmp_path):
    xyz = [(0, 0, 0), (1, 0, 0), (2, 1, 0)]
    ref = _sdf(tmp_path / "ref.sdf", "O=C[O-]", xyz)
    cand = _sdf(tmp_path / "cand.sdf", "O=CO", xyz[::-1])
    assert rmsd.symmetry_rmsd(ref, cand) == 0


def test_all_mapping_batches_contribute_to_minimum(tmp_path):
    # Six equivalent atoms give 720 permutations. Only the reverse mapping scores zero.
    xyz = [(i, 0, 0) for i in range(6)]
    ref = _sdf(tmp_path / "ref.sdf", "C.C.C.C.C.C", xyz)
    cand = _sdf(tmp_path / "cand.sdf", "C.C.C.C.C.C", xyz[::-1])
    assert rmsd.symmetry_rmsd(ref, cand) == 0


def test_incomplete_symmetry_search_cannot_report_a_score(tmp_path, monkeypatch, capsys):
    path = _sdf(tmp_path / "a.sdf", "CC", [(0, 0, 0), (1, 0, 0)])
    monkeypatch.setattr(rmsd, "_MAX_MAPPED_INDICES", 4)
    assert rmsd.symmetry_rmsd(path, path) == 0
    monkeypatch.setattr(rmsd, "_MAX_MAPPED_INDICES", 2)
    assert rmsd.compute_symmetry_rmsd(path, path, "unused") is None
    assert "capacity exceeded" in capsys.readouterr().out


@pytest.mark.parametrize("smiles", ["CCC", "CCCO", "CC(C)C", "C1CCC1"])
def test_requires_matching_elements_and_complete_connectivity(tmp_path, smiles):
    xyz = [(i, 0, 0) for i in range(4)]
    ref = _sdf(tmp_path / "ref.sdf", "CCCC", xyz)
    cand = _sdf(tmp_path / "cand.sdf", smiles, xyz[: Chem.MolFromSmiles(smiles).GetNumAtoms()])
    with pytest.raises(ValueError, match="graphs differ"):
        rmsd.symmetry_rmsd(ref, cand)


def test_first_record_only_and_unreadable_candidate(tmp_path, capsys):
    ref = _sdf(tmp_path / "ref.sdf", "C", [(0, 0, 0)])
    cand = tmp_path / "cand.sdf"
    _sdf(cand, "C", [(0, 0, 2)])
    cand.write_bytes(cand.read_bytes() + Path(ref).read_bytes())
    assert rmsd.symmetry_rmsd(ref, str(cand)) == 2
    cand.write_text("invalid record\n$$$$\n")
    assert rmsd.compute_symmetry_rmsd(ref, str(cand), "unused") is None
    assert str(cand) in capsys.readouterr().out


def test_no_heavy_atoms(tmp_path):
    path = _sdf(tmp_path / "h.sdf", "[H][H]", [(0, 0, 0), (1, 0, 0)])
    with pytest.raises(ValueError, match="No heavy atoms"):
        rmsd.symmetry_rmsd(path, path)
