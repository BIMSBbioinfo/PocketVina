"""Open Babel installation checks run in fresh interpreters to catch native loader failures."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("imports", [
    "from openbabel import pybel; from rdkit import Chem",
    "from rdkit import Chem; from openbabel import pybel; from rdkit.Chem.MolStandardize import rdMolStandardize",
    "import pocketvina; from rdkit.Chem.MolStandardize import rdMolStandardize",
])
def test_openbabel_and_rdkit(imports):
    subprocess.run([sys.executable, "-c", imports], cwd=ROOT, check=True, timeout=60)


def test_openbabel_formats_and_cli():
    from openbabel import pybel

    assert {"mol", "mol2", "mmcif", "pdb", "pdbqt", "sdf"} <= pybel.informats.keys()
    assert {"mol2", "pdb", "pdbqt"} <= pybel.outformats.keys()
    cli = shutil.which("obabel", path=str(Path(sys.executable).parent))
    assert cli is not None
    output = subprocess.check_output([cli, "-V"], text=True, timeout=30)
    assert output.startswith("Open Babel ")
