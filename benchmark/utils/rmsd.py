"""Symmetry-corrected heavy-atom RMSD in the original coordinate frame."""

import math
from itertools import batched

from rdkit import Chem
from rdkit.Chem import rdMolAlign

# Bound the total number of atom indices materialized by GetSubstructMatches.
_MAX_MAPPED_INDICES = 2_000_000


def _heavy_graph(path: str) -> Chem.Mol:
    """Read the first SDF record and keep only elements, connectivity and coordinates."""
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
    mol = next(iter(supplier), None)
    if mol is None:
        raise ValueError(f"Could not read molecule from {path}")
    try:
        Chem.SanitizeMol(mol)
    except (Chem.KekulizeException, Chem.AtomValenceException):
        print(f"Warning: Issue sanitizing {path}.")
    try:
        mol = Chem.RemoveHs(mol, implicitOnly=False, updateExplicitCount=True, sanitize=True)
    except Exception as exc:
        print(f"Error removing hydrogens from {path}: {exc}")

    # Explicitly drop residual hydrogens, including isotopes retained by RemoveHs.
    graph = Chem.RWMol()
    indices = {
        atom.GetIdx(): graph.AddAtom(Chem.Atom(atom.GetAtomicNum()))
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() != 1
    }
    if not indices:
        raise ValueError(f"No heavy atoms in {path}")
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in indices and b in indices:
            graph.AddBond(indices[a], indices[b], Chem.BondType.SINGLE)

    source = mol.GetConformer()
    conf = Chem.Conformer(len(indices))
    for old, new in indices.items():
        position = source.GetAtomPosition(old)
        if not all(map(math.isfinite, position)):
            raise ValueError(f"Nonfinite coordinates in {path}")
        conf.SetAtomPosition(new, position)
    graph.AddConformer(conf)
    return graph


def symmetry_rmsd(ref_file: str, cand_file: str) -> float:
    """Return the minimum RMSD over complete atom mappings without fitting the poses."""
    ref, cand = _heavy_graph(ref_file), _heavy_graph(cand_file)
    n = ref.GetNumAtoms()
    mismatch = "Reference and candidate heavy-atom graphs differ"
    if n != cand.GetNumAtoms() or ref.GetNumBonds() != cand.GetNumBonds():
        raise ValueError(mismatch)

    # Ask for one extra mapping so a truncated search can never produce a score.
    limit = _MAX_MAPPED_INDICES // n
    matches = ref.GetSubstructMatches(cand, uniquify=False, maxMatches=limit + 1)
    if not matches:
        raise ValueError(mismatch)
    if len(matches) > limit:
        raise ValueError("RMSD symmetry mapping capacity exceeded")

    best = math.inf
    for batch in batched(matches, 256):
        mappings = [list(enumerate(match)) for match in batch]
        value = rdMolAlign.CalcRMS(cand, ref, map=mappings, symmetrizeConjugatedTerminalGroups=False)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid RMSD result")
        best = min(best, value)
    return best


def compute_symmetry_rmsd(ref_file: str, cand_file: str, protein_file: str) -> tuple[float, None, None] | None:
    """Keep the benchmark tuple format and skip candidates that cannot be scored."""
    try:
        return symmetry_rmsd(ref_file, cand_file), None, None
    except Exception as exc:
        print(f"Error computing RMSD for {cand_file}: {exc}")
        return None
