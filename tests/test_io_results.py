"""pocketvina.io.results.Results: tables, DuckDB views, poses, structures and exports of a results directory."""
import csv
import hashlib
import importlib.util
import io
import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from rdkit import Chem

import fake_engine as fe
from pocketvina import convert, pdbqt
from pocketvina.io import results as results_mod
from pocketvina.io import sas, tables
from pocketvina.io.importer import import_legacy
from pocketvina.io.pb import PoseBustersIntegrityError
from pocketvina.io.results import COMBINED_COLUMNS, Results, short_floats
from pocketvina.io.writer import ProteinWriter, ResultsDir

PID = "AF-Q96LA5-F1-model_v4"
PID2 = "AF-P12345-F1-model_v4"
NAMES = ("molecule2", "molecule5", "molecule10")
HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None


def csv_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], sorted(rows[1:])


def sdf_records(data: bytes) -> list:
    return list(Chem.ForwardSDMolSupplier(io.BytesIO(data), removeHs=False))


def add_receptor_copy(root: Path, new_base: str):
    """Make the legacy run in ``root`` hold a second protein: a copy of the receptor with the same outputs."""
    s, p = root / "proteins" / "structures", root / "proteins" / "pockets"
    shutil.copy(s / f"{PID}.pdbqt", s / f"{new_base}.pdbqt")
    shutil.copy(p / f"{PID}.csv", p / f"{new_base}.csv")
    for f in sorted((root / "batch_1_out").glob(f"{PID}-pocket*_out.pdbqt")):
        shutil.copy(f, f.with_name(new_base + f.name[len(PID):]))


@pytest.fixture(scope="module")
def res(real_run, tmp_path_factory):
    path = import_legacy(str(real_run.root), str(tmp_path_factory.mktemp("results") / "results"),
                         str(real_run.smiles_csv))
    with Results(path) as r:
        yield r


@pytest.fixture(scope="module")
def two_proteins(real_run, tmp_path_factory):
    base = tmp_path_factory.mktemp("two")
    legacy = base / "legacy"
    shutil.copytree(real_run.root, legacy)
    add_receptor_copy(legacy, PID2)
    with Results(import_legacy(str(legacy), str(base / "results"), str(real_run.smiles_csv))) as r:
        yield r


@pytest.fixture
def res_copy(res, tmp_path):
    dst = tmp_path / "results"
    shutil.copytree(res.path, dst)
    with Results(dst) as r:
        yield r


# --- opening, proteins, tables -------------------------------------------------------------------------------------

def test_open(tmp_path, res):
    with pytest.raises(FileNotFoundError, match="MANIFEST.json"):
        Results(tmp_path)
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"format": "something-else"}))
    with pytest.raises(ValueError, match="format"):
        Results(tmp_path)
    assert repr(res) == f"Results({res.path!r})" and os.fspath(res) == res.path
    assert res.manifest()["params"]["source"] == "import_legacy"
    assert res.manifest(PID)["protein_id"] == PID


def test_proteins_and_tables(res, real_run):
    assert res.proteins() == [PID]
    lig = res.ligands()
    assert tuple(lig["ligand_id"]) == NAMES and list(lig.columns) == tables.LIGANDS.names
    assert list(res.ligands(columns=["ligand_id"]).columns) == ["ligand_id"]
    expected = dict(pockets=real_run.n_pockets, modes=36, pairs=3, pocket_runs=6)
    for name, n in expected.items():
        all_rows, one = getattr(res, name)(), getattr(res, name)(PID)
        assert len(all_rows) == n and all_rows.equals(one) and all_rows.equals(getattr(res, name)([PID]))
        # pairs() appends derived columns (ligand_efficiency, pb_valid) after the stored ones
        assert list(all_rows.columns)[:len(tables.SCHEMAS[name].names)] == tables.SCHEMAS[name].names
    assert res.table("proteins")["n_pockets_docked"].tolist() == [2]
    modes = res.modes(columns=["mode", "affinity"])
    assert list(modes.columns) == ["mode", "affinity"] and modes["affinity"].dtype == np.float32


def test_bad_arguments(res):
    for bad in ("nope", "../x", ""):
        with pytest.raises(KeyError, match="not in"):
            res.modes(bad)
    with pytest.raises(TypeError):
        res.pose_block(1, "molecule2", 1)
    with pytest.raises(ValueError, match="invalid table name"):
        res.table("../tables")
    with pytest.raises(KeyError, match="no table"):
        res.table("posebusters")
    with pytest.raises(ValueError, match="not split by protein"):
        res.table("ligands", PID)


def test_ligand_resolution(res):
    assert [res.ligand_idx(n) for n in NAMES] == [0, 1, 2]
    assert res.ligand_idx(np.int64(1)) == 1 and res.ligand_id(2) == "molecule10"
    with pytest.raises(KeyError):
        res.ligand_idx("nope")
    with pytest.raises(KeyError):
        res.ligand_idx(3)
    with pytest.raises(KeyError):
        res.ligand_idx(-1)
    with pytest.raises(TypeError):
        res.ligand_idx(True)
    with pytest.raises(TypeError):
        res.ligand_idx(1.0)


# --- poses and structures ------------------------------------------------------------------------------------------

def test_pose_blocks_byte_identical(res, real_run):
    for name in real_run.docked:
        for k in real_run.pockets:
            raw = real_run.output(name, k).read_bytes()
            assert res.pose_block(PID, name, k).encode("utf-8", "surrogateescape") == raw
            assert res.pose_block(PID, NAMES.index(name), k).encode() == raw


def test_pose_models(res, real_run):
    modes = res.modes(PID)
    for row in modes.itertuples():
        raw = real_run.output(NAMES[row.ligand_idx], row.pocket).read_bytes()
        model = res.pose_model(PID, int(row.ligand_idx), int(row.pocket), int(row.mode)).encode()
        assert model == pdbqt.model(raw, row.mode) == raw[row.raw_offset:row.raw_offset + row.raw_length]
        assert model.startswith(b"MODEL %d\n" % row.mode) and model.rstrip().endswith(b"ENDMDL")
    with pytest.raises(IndexError):
        res.pose_model(PID, "molecule2", 1, 10)


def test_missing_poses(res):
    with pytest.raises(KeyError, match="no engine output"):
        res.pose_block(PID, "molecule10", 1)
    for pocket in (0, 3, -1):
        with pytest.raises(KeyError, match="no pocket"):
            res.pose_block(PID, "molecule2", pocket)
    with pytest.raises(KeyError):
        res.pose_block(PID, "nope", 1)
    with pytest.raises(KeyError):
        res.top_sdf("nope", "molecule2")


def test_top_sdf(res, real_run):
    pairs = res.pairs(PID).set_index("ligand_id")
    smiles = real_run.smiles()
    for name in real_run.docked:
        text = res.top_sdf(PID, name)
        assert hashlib.sha256(text.encode()).digest() == pairs.loc[name, "top_sha256"]
        (mol,) = sdf_records(text.encode())
        assert mol.GetProp("_Name") == name and int(mol.GetProp("pocket")) == pairs.loc[name, "best_pocket"]
        assert convert.same_molecule(mol, smiles[name])
    assert res.top_sdf(PID, "molecule10") is None
    assert res.top_sdf(PID, 0) == res.top_sdf(PID, "molecule2")


def test_structure(res, real_run):
    assert res.structure(PID) == real_run.receptor.read_bytes()
    assert res.structure_path(PID) == os.path.join(res.path, "structures", f"{PID}.pdbqt.gz")


def test_structure_fallback_and_missing(res_copy, real_run):
    manifest_file = Path(res_copy.path, "manifest", f"{PID}.json")
    manifest = json.loads(manifest_file.read_text())
    del manifest["files"][f"structures/{PID}.pdbqt.gz"]  # e.g. a manifest of another writer
    manifest_file.write_text(json.dumps(manifest))
    plain = Path(res_copy.path, "structures", f"{PID}.pdb")
    plain.write_bytes(b"ATOM\n")
    assert res_copy.structure_path(PID) == os.path.join(res_copy.path, "structures", f"{PID}.pdbqt.gz")
    Path(res_copy.structure_path(PID)).unlink()
    assert res_copy.structure(PID) == b"ATOM\n"
    plain.unlink()
    with pytest.raises(FileNotFoundError):
        res_copy.structure(PID)


def test_sas(res_copy, caplog):
    """Results.sas: None for results without SAS points (here imported from a legacy run), also when a file is there
    that the protein's manifest does not list (left by an earlier run of the protein); the points of a listed file;
    None and a warning for a damaged one. Docking runs write it: test_pipeline."""
    assert res_copy.sas(PID) is None
    data = {"protein": PID, "pockets": {"1": [[1.25, -2.5, 3.75, 0.5]]}, "other_pockets": {"3": [[1.2, 2.5, 3.8, 0.3]]},
            "rest": [[0.1, 0.2, 0.3, 0.01]]}
    path = Path(res_copy.path, "sas", f"{PID}.json.gz")
    path.parent.mkdir()
    path.write_bytes(sas.encode(data))
    assert res_copy.sas(PID) is None
    manifest_file = Path(res_copy.path, "manifest", f"{PID}.json")
    manifest = json.loads(manifest_file.read_text())
    raw = path.read_bytes()
    manifest["files"][f"sas/{PID}.json.gz"] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest_file.write_text(json.dumps(manifest))
    assert res_copy.sas(PID) == data
    path.write_bytes(raw[:len(raw) // 2])
    with caplog.at_level(logging.WARNING, logger="pocketvina.io.results"):
        assert res_copy.sas(PID) is None
    assert f"{PID}: cannot read the SAS points" in caplog.text
    with pytest.raises(KeyError, match="not in"):
        res_copy.sas("1fbl")


# --- DuckDB --------------------------------------------------------------------------------------------------------

def test_duckdb_views(res):
    pytest.importorskip("duckdb")
    con = res.duckdb()
    counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in results_mod.TABLES}
    assert counts == dict(ligands=3, proteins=1, pockets=22, pocket_runs=6, modes=36, pairs=3)
    best = con.execute("""
        SELECT l.ligand_id, min(m.affinity) AS vina FROM modes m JOIN ligands l USING (ligand_idx)
        GROUP BY l.ligand_id ORDER BY vina""").fetchdf()
    pairs = res.pairs().dropna(subset=["vina"]).sort_values("vina")
    assert list(best["ligand_id"]) == list(pairs["ligand_id"])
    assert np.array_equal(best["vina"].to_numpy(np.float32), pairs["vina"].to_numpy(np.float32))
    cols = [r[0] for r in con.execute("DESCRIBE modes").fetchall()]
    assert cols == tables.MODES.names


def _plain_values(df: pd.DataFrame) -> list:
    """Rows of a DataFrame as tuples of plain values (None for NULL / NaN / NA, bytes for binary), to compare a
    DuckDB result with a pandas one whatever the dtypes."""
    def plain(v):
        if isinstance(v, (bytes, bytearray, memoryview)):
            return bytes(v)
        return None if pd.isna(v) else v.item() if isinstance(v, np.generic) else v
    return [tuple(plain(v) for v in row) for row in df.itertuples(index=False)]


def _sorted_pairs(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["protein_id", "ligand_idx"], kind="stable").reset_index(drop=True)


def write_pb_part(results_path, pid: str, rows: list) -> Path:
    """A ``tables/posebusters/<pid>.parquet`` with these (ligand_idx, ligand_id, pocket, mode, pb_status, pb_valid)
    rows (no pose file checksum in its metadata: read as current)."""
    path = Path(results_path, "tables", "posebusters", f"{pid}.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    tables.write_table([dict(protein_id=pid, ligand_idx=i, ligand_id=lid, pocket=k, mode=m, pb_config="dock",
                             pb_version="test", pb_status=status, pb_valid=valid, pb_mask=0, pb_na_mask=0)
                        for i, lid, k, m, status, valid in rows], tables.POSEBUSTERS, path)
    return path


def test_duckdb_pairs_view(res):
    """The pairs view has the columns of pairs() and its values: ligand_efficiency, and pb_valid NULL without
    PoseBusters results (pairs() then has no pb_valid column)."""
    pytest.importorskip("duckdb")
    con = res.duckdb()
    assert [r[0] for r in con.execute("DESCRIBE pairs").fetchall()] == results_mod.PAIRS_VIEW.names
    assert results_mod.PAIRS_VIEW.names == tables.PAIRS.names + ["pb_valid", "ligand_efficiency"]
    got = _sorted_pairs(con.execute("SELECT * FROM pairs").fetchdf())
    want = _sorted_pairs(res.pairs())
    assert "pb_valid" not in want.columns and got["pb_valid"].isna().all()
    assert _plain_values(got.drop(columns=["pb_valid"])) == _plain_values(want)
    n_heavy = res.ligands().set_index("ligand_idx").n_heavy
    docked = got[got.vina.notna()]
    assert docked.ligand_efficiency.tolist() == [-short_floats([v])[0] / n_heavy[i]
                                                 for i, v in zip(docked.ligand_idx, docked.vina, strict=False)]
    assert con.execute("SELECT ligand_id, round(ligand_efficiency, 4) FROM pairs WHERE vina < -6 "
                       "ORDER BY ligand_efficiency DESC").fetchall() == [("molecule2", round(6.3 / n_heavy[0], 4))]


def test_best_scores(two_proteins, tmp_path):
    """One row per docked protein x ligand, best score first (viz.table without the SMILES), all rows by default;
    the same columns once there are PoseBusters results (PoseBusters runs only sometimes)."""
    from pocketvina import viz

    df = two_proteins.best_scores()
    assert list(df.columns) == ["protein_id", "ligand_id", "vina", "best_pocket", "best_mode", "ligand_efficiency"]
    pd.testing.assert_frame_equal(df, viz.table(two_proteins, top=None).drop(columns="smiles_docked"))
    assert len(df) == 4 and df["vina"].is_monotonic_increasing  # molecule10 has no pose
    assert set(zip(df.protein_id, df.ligand_id, strict=False)) == {
        (p, m) for p in (PID, PID2) for m in ("molecule2", "molecule5")
    }
    assert df["vina"].tolist() == pytest.approx([-6.3, -6.3, -5.2, -5.2])
    pd.testing.assert_frame_equal(two_proteins.best_scores(top=3), df.head(3))
    pd.testing.assert_frame_equal(two_proteins.best_scores(protein=[PID2, PID]), df)
    only = two_proteins.best_scores(protein=PID2, top=1)
    assert only[["protein_id", "ligand_id"]].values.tolist() == [[PID2, "molecule2"]]
    with pytest.raises(KeyError, match="protein 'nope'"):
        two_proteins.best_scores(protein="nope")
    with pytest.raises(ValueError, match="top must be"):
        two_proteins.best_scores(top=-1)

    path = tmp_path / "results"
    shutil.copytree(two_proteins.path, path)
    write_pb_part(path, PID, [(0, "molecule2", 2, 1, "valid", True), (1, "molecule5", 1, 1, "invalid", False)])
    with Results(path) as r:
        assert {"pb_status", "pb_valid"} <= set(viz.table(r, top=None).columns)  # viz.table shows them, as before
        pd.testing.assert_frame_equal(r.best_scores(), df)
        pd.testing.assert_frame_equal(r.best_scores(protein=PID, top=1),
                                      df[df.protein_id == PID].head(1).reset_index(drop=True))


def _reference_ranking(r, proteins):
    """The full DataFrame calculation, independent of the ranking query."""
    pairs = r.pairs(proteins)
    eligible = pairs[(pairs.best_pocket >= 1) & pairs.vina.notna()]
    ligands = r.ligands(columns=["ligand_idx", "smiles_docked"])
    df = eligible.merge(ligands, on="ligand_idx", how="left")
    df = df.sort_values(["vina", "protein_id", "ligand_idx"], kind="stable").reset_index(drop=True)
    columns = list(results_mod.BEST_SCORES_COLUMNS)
    columns.insert(2, "smiles_docked")
    columns.extend(c for c in ("pb_status", "pb_valid") if c in df and df[c].notna().any())
    return df[columns]


def test_ranked_frames_match_full_calculation(two_proteins, tmp_path):
    """Check ties, repeated proteins, one-shot iterators and columns present only below the limit."""
    from pocketvina import viz

    path = tmp_path / "user's run=1"
    shutil.copytree(two_proteins.path, path)
    write_pb_part(path, PID, [(1, "molecule5", 1, 1, "invalid", False),
                              (1, "molecule5", 1, 1, "invalid", False),
                              (0, "molecule2", 1, 1, "valid", True)])  # wrong pocket
    with Results(path) as r:
        for proteins in ([PID, PID2], [PID, PID], [PID2], []):
            expected = _reference_ranking(r, proteins)
            scores = expected[list(results_mod.BEST_SCORES_COLUMNS)]
            for top in (None, 0, np.int64(1), 3, 100):
                limit = len(expected) if top is None else top
                actual = viz.table(r, top=top, protein=iter(proteins))
                pd.testing.assert_frame_equal(actual, expected.head(limit), check_exact=True)
                pd.testing.assert_frame_equal(r.best_scores(iter(proteins), top), scores.head(limit), check_exact=True)
        assert viz.table(r, top=1).pb_valid.isna().all()
        assert viz.table(r, protein=PID).pb_status.iloc[1] == "invalid"
        for invalid in (False, True, -1):
            with pytest.raises(ValueError, match="top must be"):
                r.best_scores(top=invalid)
        with pytest.raises(TypeError):
            r.best_scores(top=1.5)


def test_ranking_excludes_nan_across_parquet_parts(two_proteins, tmp_path):
    """Finite Parquet min/max statistics do not rule out NaNs in the same column."""
    from pocketvina import viz, workspace

    root = tmp_path / "results"
    shutil.copytree(two_proteins.path, root)
    path = root / "tables" / "pairs" / f"{PID}.parquet"
    pairs = pq.read_table(path).to_pylist()
    pairs[0]["vina"] = float("nan")  # positive pocket, missing score
    pairs[1].update(vina=-999.0, best_pocket=-1)  # finite score, missing pocket
    tables.write_table(pairs, tables.PAIRS, path)
    with Results(root) as r:
        expected = _reference_ranking(r, None)
        assert expected.protein_id.tolist() == [PID2, PID2]
        pd.testing.assert_frame_equal(viz.table(r), expected, check_exact=True)
        scores = expected[list(results_mod.BEST_SCORES_COLUMNS)]
        pd.testing.assert_frame_equal(r.best_scores(), scores, check_exact=True)
        head, total = r._best_scores_head(None, 10)
        assert total == 2
        pd.testing.assert_frame_equal(head, scores, check_exact=True)
        listed, counts, *_ = workspace._listed(r, [PID, PID2], 10, None)
        assert counts == {PID: 0, PID2: 2} and listed.protein_id.tolist() == [PID2, PID2]


def test_ranking_missing_counts_and_stored_status(res_copy):
    from pocketvina import viz

    root = Path(res_copy.path, "tables")
    ligands = pq.read_table(root / "ligands.parquet").to_pylist()
    ligands[0]["n_heavy"], ligands[1]["n_heavy"] = None, 0
    tables.write_table(ligands, tables.LIGANDS, root / "ligands.parquet")
    path = root / "pairs" / f"{PID}.parquet"
    pairs = pq.read_table(path).to_pylist()
    pairs[1]["pb_status"] = "timeout"
    tables.write_table(pairs, tables.PAIRS, path)
    df = viz.table(res_copy, top=1)
    assert df.pb_status.tolist() == [None] and "pb_valid" not in df
    assert res_copy.best_scores().ligand_efficiency.isna().all()
    assert viz.table(res_copy, top=2**64).pb_status.tolist() == [None, "timeout"]
    for row in pairs:
        row["vina"] = float("nan")
    tables.write_table(pairs, tables.PAIRS, path)
    expected = _reference_ranking(res_copy, [PID])
    assert expected.empty and "pb_status" not in expected
    pd.testing.assert_frame_equal(viz.table(res_copy), expected, check_exact=True)


@pytest.mark.parametrize("rich", [False, True])
def test_rankings_materialize_only_the_requested_rows(res_copy, monkeypatch, rich):
    import duckdb

    from pocketvina import viz

    path = Path(res_copy.path, "tables", "pairs", f"{PID}.parquet")
    template = pq.read_table(path).slice(0, 1).to_pylist()[0]
    rows = [dict(template, ligand_idx=i, ligand_id=f"mol{i}", vina=-6.3) for i in reversed(range(10000))]
    rows += [dict(template, vina=-99.0, best_pocket=-1), dict(template, vina=float("nan"))]
    tables.write_table(rows, tables.PAIRS, path)
    connect = duckdb.connect
    fetched = []

    class Connection:
        def __init__(self):
            self.db = connect()

        def __getattr__(self, name):
            return getattr(self.db, name)

        def execute(self, query, *args, **kwargs):
            if not rich:
                assert "count(" not in query.lower()
            self.db.execute(query, *args, **kwargs)
            return self

        def df(self):
            df = self.db.df()
            fetched.append(len(df))
            return df

    def unexpected(*args, **kwargs):
        pytest.fail("ranking loaded a full table or unrequested metadata")

    monkeypatch.setattr(duckdb, "connect", Connection)
    monkeypatch.setattr(res_copy, "pairs", unexpected)
    monkeypatch.setattr(res_copy, "ligands", unexpected)
    if not rich:
        monkeypatch.setattr(res_copy, "_posebusters_files", unexpected)
    for n in (0, 3):
        actual = viz.table(res_copy, top=n) if rich else res_copy.best_scores(top=n)
        assert actual.ligand_id.tolist() == [f"mol{i}" for i in range(n)]
        if n:
            assert actual.ligand_efficiency.iloc[0] == 6.3 / 26
    assert fetched == [0, 3]


def test_best_scores_head(two_proteins, tmp_path, monkeypatch):
    """_best_scores_head (the table at the end of a run): the first n rows of best_scores() (same values, order with
    tied scores, dtypes) and its number of rows, read with DuckDB, not by loading every pair; also with PoseBusters
    results, for some proteins, and with nothing docked."""
    pytest.importorskip("duckdb")
    df = two_proteins.best_scores()
    assert df.protein_id.dtype == df.ligand_id.dtype == object
    path = tmp_path / "results"
    shutil.copytree(two_proteins.path, path)
    write_pb_part(path, PID, [(0, "molecule2", 2, 1, "valid", True)])

    def no_full_read(*args, **kwargs):
        raise AssertionError("every pair read")

    with Results(path) as r:
        monkeypatch.setattr(Results, "pairs", no_full_read)
        for n in (0, 1, 3, 4, 50):
            head, total = r._best_scores_head(None, n)
            pd.testing.assert_frame_equal(head, df.head(n))
            assert total == 4
        head, total = r._best_scores_head([PID2], 1)
        pd.testing.assert_frame_equal(head, df[df.protein_id == PID2].head(1).reset_index(drop=True))
        assert total == 2
        monkeypatch.undo()
        head, total = r._best_scores_head([], 50)
        assert head.empty and list(head.columns) == list(results_mod.BEST_SCORES_COLUMNS) and total == 0


def test_results_from_the_package():
    """``from pocketvina import Results`` works, but ``from pocketvina import *`` does not load pyarrow for it."""
    import pocketvina

    assert pocketvina.Results is Results
    assert "Results" not in pocketvina.__all__


def test_duckdb_pairs_view_with_posebusters(two_proteins, tmp_path):
    """pb_status / pb_valid of the PoseBusters row of the best pose, joined as pairs() does: rows of other poses do
    not count (pb_status stays the pairs table's), identical checks count once, and parts that do not
    match the protein's pose file are left out."""
    pytest.importorskip("duckdb")
    path = tmp_path / "results"
    shutil.copytree(two_proteins.path, path)
    best = two_proteins.pairs().set_index(["protein_id", "ligand_idx"])
    k2, m2 = (int(v) for v in best.loc[(PID, 0), ["best_pocket", "best_mode"]])
    k5, m5 = (int(v) for v in best.loc[(PID, 1), ["best_pocket", "best_mode"]])
    k10, m10 = (int(v) for v in best.loc[(PID, 2), ["best_pocket", "best_mode"]])  # no pose
    write_pb_part(path, PID, [(0, "molecule2", k2, m2, "valid", True),
                              (0, "molecule2", k2, m2, "valid", True),  # an identical repeat
                              (1, "molecule5", k5, m5 + 1, "invalid", False),  # another pose
                              (2, "molecule10", k10, m10, "no_pose", None)])
    write_pb_part(path, PID2, [(1, "molecule5", k5, m5, "timeout", None), (0, "molecule2", k2, m2, "invalid", False)])
    with Results(path) as r:
        con = r.duckdb()
        got = _sorted_pairs(con.execute("SELECT * FROM pairs").fetchdf())
        want = _sorted_pairs(r.pairs())
        assert list(got.columns) == list(want.columns) == results_mod.PAIRS_VIEW.names
        assert _plain_values(got) == _plain_values(want)
        assert [(p, i, s, v) for p, i, s, v in _plain_values(got[["protein_id", "ligand_idx", "pb_status",
                                                                   "pb_valid"]])] == sorted([
            (PID, 0, "valid", True), (PID, 1, None, None), (PID, 2, "no_pose", None),
            (PID2, 0, "invalid", False), (PID2, 1, "timeout", None), (PID2, 2, None, None)])
        assert con.execute("SELECT count(*) FROM posebusters").fetchone() == (5,)
        assert con.execute("SELECT count(*) FROM pairs WHERE pb_valid").fetchone() == (1,)

    # a part made from another pose file (the protein was docked again since): left out, as by pairs()
    part = Path(path, "tables", "posebusters", f"{PID2}.parquet")
    table = pq.read_table(part)
    pq.write_table(table.replace_schema_metadata({**(table.schema.metadata or {}),
                                                  results_mod.PB_POSES_META: b"0" * 64}), part)
    with Results(path) as r:
        got = _sorted_pairs(r.duckdb().execute("SELECT * FROM pairs").fetchdf())
        assert _plain_values(got) == _plain_values(_sorted_pairs(r.pairs()))
        assert got[got.protein_id == PID2].pb_status.isna().all()


def test_posebusters_rejects_misplaced_checks(two_proteins, tmp_path):
    """The owner is the protein named by the part, independently of selection order."""
    pytest.importorskip("duckdb")
    path = tmp_path / "results"
    shutil.copytree(two_proteins.path, path)
    k, m = (int(v) for v in two_proteins.pairs(PID).set_index("ligand_idx").loc[0, ["best_pocket", "best_mode"]])
    assert two_proteins.proteins() == [PID2, PID]  # PID2's part is read first
    folder = Path(path, "tables", "posebusters")
    folder.mkdir(parents=True, exist_ok=True)
    for pid, rows in ((PID, [(PID, m, "valid", True)]),
                      # the third row is PID's best pose of molecule2 again, at a later row than in PID's own part
                      (PID2, [(PID2, m, "invalid", False), (PID2, m + 1, "timeout", None), (PID, m, "error", None)])):
        tables.write_table([dict(protein_id=p, ligand_idx=0, ligand_id="molecule2", pocket=k, mode=mode,
                                 pb_config="dock", pb_version="test", pb_status=status, pb_valid=valid, pb_mask=0,
                                 pb_na_mask=0) for p, mode, status, valid in rows],
                           tables.POSEBUSTERS, folder / f"{pid}.parquet")
    with Results(path) as r:
        for read in (r.pairs, r.duckdb, r.posebusters, lambda: r.pairs([PID, PID2])):
            with pytest.raises(PoseBustersIntegrityError, match="wrong-owner") as exc:
                read()
            assert exc.value.protein == PID2 and exc.value.key == (PID, 0, k, m)
        assert r.pairs(PID).pb_status.iloc[0] == "valid"
        assert len(r.posebusters(PID)) == 1


def test_empty_results(tmp_path):
    rd = ResultsDir(tmp_path / "results")
    rd.init_run({"source": "test"}, pd.DataFrame(dict(ligand_idx=[0], ligand_id=["a"], smiles_input=["C"],
                                                      prep_method="standard", status="ok")))
    with Results(rd.path) as r:
        assert r.proteins() == []
        assert len(r.modes()) == 0 and list(r.modes().columns) == tables.MODES.names
        for read in (r.modes, r.posebusters):
            projected = read(columns=["uniprot", "protein_id"])
            assert projected.empty and list(projected.columns) == ["uniprot", "protein_id"]
            assert projected.uniprot.dtype == projected.protein_id.dtype == object
        header, rows = csv_rows(r.to_combined_csv(tmp_path / "c.csv"))
        assert header == list(COMBINED_COLUMNS) and rows == []
        assert r.export(tmp_path / "out", "all", "pdbqt") == []
        if HAS_DUCKDB:
            con = r.duckdb()
            assert con.execute("SELECT count(*) FROM modes").fetchone() == (0,)
            assert con.execute("SELECT count(*) FROM ligands").fetchone() == (1,)
            assert con.execute("SELECT count(*) FROM pairs").fetchone() == (0,)
            assert [c[0] for c in con.execute("DESCRIBE pairs").fetchall()] == results_mod.PAIRS_VIEW.names


def test_uncommitted_parts_are_ignored(res_copy):
    root = Path(res_copy.path)
    for name in ("modes", "pairs"):  # parts of a protein whose commit did not finish
        shutil.copy(root / "tables" / name / f"{PID}.parquet", root / "tables" / name / "half_done.parquet")
    assert len(res_copy.modes()) == 36 and len(res_copy.pairs()) == 3
    if HAS_DUCKDB:
        assert res_copy.duckdb().execute("SELECT count(*) FROM modes").fetchone() == (36,)
    (root / "manifest" / f"{PID}.json").unlink()
    assert res_copy.proteins() == [] and len(res_copy.modes()) == 0
    with pytest.raises(KeyError):
        res_copy.pose_block(PID, "molecule2", 1)


def test_duckdb_views_ignore_parts_added_later(res_copy):
    """Another process committing a protein after duckdb(): its parts appear before its manifest."""
    pytest.importorskip("duckdb")
    con = res_copy.duckdb()
    folder = Path(res_copy.path, "tables")
    for name in ("modes", "pairs"):
        shutil.copy(folder / name / f"{PID}.parquet", folder / name / "being_committed.parquet")
    assert con.execute("SELECT count(*) FROM modes").fetchone() == (36,)
    assert con.execute("SELECT count(*) FROM pairs").fetchone() == (3,)


def test_key_value_folder_in_path_is_not_a_column(res, tmp_path):
    """A results folder below "run=1/": no "run" column (Hive partitioning) in the tables or the DuckDB views."""
    root = tmp_path / "run=1" / "results"
    shutil.copytree(res.path, root)
    write_pb_part(root, PID, [(0, "molecule2", 1, 1, "valid", True)])
    with Results(root) as r:
        for name in results_mod.TABLES:
            assert list(r.table(name).columns) == tables.SCHEMAS[name].names, name
        assert "run" not in r.pairs().columns and "run" not in r.posebusters().columns
        if HAS_DUCKDB:
            con = r.duckdb()
            for name in (*results_mod.TABLES, "posebusters"):
                assert "run" not in [c[0] for c in con.execute(f"DESCRIBE {name}").fetchall()], name
            assert [c[0] for c in con.execute("DESCRIBE pairs").fetchall()] == results_mod.PAIRS_VIEW.names
            assert con.execute("SELECT count(*) FROM modes").fetchone() == (36,)


def test_two_proteins(two_proteins, real_run, tmp_path):
    r = two_proteins
    assert r.proteins() == sorted([PID, PID2])
    modes = r.modes()
    assert len(modes) == 72 and list(dict.fromkeys(modes["protein_id"])) == sorted([PID, PID2])
    assert len(r.modes([PID2])) == 36 and r.pairs(PID2)["uniprot"].tolist() == ["P12345"] * 3
    assert r.pose_block(PID2, "molecule5", 2).encode() == real_run.output("molecule5", 2).read_bytes()
    if HAS_DUCKDB:
        con = r.duckdb()
        assert con.execute("SELECT count(DISTINCT protein_id) FROM modes").fetchone() == (2,)
    header, rows = csv_rows(r.to_combined_csv(tmp_path / "c.csv"))
    assert {row[0].rsplit("-pocket", 1)[0] for row in rows} == {PID, PID2} and len(rows) == 72
    _, one = csv_rows(r.to_combined_csv(tmp_path / "one.csv", protein=PID2))
    assert len(one) == 36


def _commit_poses(res, tmp_path, score, sdf):
    block = fe.render_pdbqt("ROOT\nENDROOT\nTORSDOF 0\n", [(score, 0.0, 0.0)]).encode()
    # Store uncompressed gzip members so equal-length payloads give equal-length files.
    with ProteinWriter(PID, len(NAMES), [1], 1, tmp_path / "staging", {}, gzip_level=0) as writer:
        writer.add_run(0, NAMES[0], 1, block, "ok")
        staged = writer.finalize(lambda i, k, model: (sdf, "ok"))
        ResultsDir(res.path).commit(PID, staged, writer.summary)
    return block


@pytest.mark.parametrize("first", ["pose", "reopen", "workspace", "pairs"])
def test_forced_reimport_refreshes_ligands(res_copy, real_run, tmp_path, first):
    r = res_copy
    ligand = NAMES[0]
    old = r.pose_model(PID, ligand, 1, 1)
    r.pairs()  # cache heavy atom counts in the original order
    if first == "reopen":
        r.close()
    with real_run.smiles_csv.open(newline="") as stream:
        rows = list(csv.reader(stream))
    rows[1], rows[2] = rows[2], rows[1]
    swapped = tmp_path / "swapped.csv"
    with swapped.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    import_legacy(str(real_run.root), r.path, str(swapped), force=True)
    with Results(r.path) as fresh:
        if first == "workspace":
            from pocketvina.workspace import workspace_data

            rows = workspace_data(r, max_ligands=1)["proteins"][0]["rows"]
            assert rows[0]["lig"] == 1
            assert rows[0]["le"] == round(6.3 / 26, 3)
        if first == "pairs":
            pd.testing.assert_frame_equal(r.pairs(), fresh.pairs())
        assert r.pose_model(PID, ligand, 1, 1) == old == fresh.pose_model(PID, ligand, 1, 1)
        assert r.ligand_idx(ligand) == 1 and r.ligand_id(0) == NAMES[1]
        assert r.manifest() == fresh.manifest()
        sdf = r.top_sdf(PID, ligand)
        assert sdf == fresh.top_sdf(PID, ligand)
        (top,) = sdf_records(sdf.encode())
        assert top.GetProp("ligand_idx") == "1"
        assert convert.same_molecule(top, real_run.smiles()[ligand])
        pd.testing.assert_frame_equal(r.pairs(), fresh.pairs())
        selection = r.select(PID, ligand)
        assert selection.vina == fresh.select(PID, ligand).vina
        exported = Path(selection.export(str(tmp_path / "selected.sdf")))
        (mol,) = sdf_records(exported.read_bytes())
        assert mol.GetProp("ligand_id") == ligand and mol.GetNumHeavyAtoms() == 26


@pytest.mark.parametrize("directory", ["run[1]", "run?", "run*"])
def test_duckdb_literal_paths(res, tmp_path, directory, monkeypatch):
    from pocketvina import viz, workspace

    # A glob would read the wrong run or both runs. Make the sibling distinguishable.
    for name, score, valid in ((directory, -7, True), ("run1", -8, False)):
        folder = tmp_path / name
        shutil.copytree(res.path, folder)
        with Results(folder) as r:
            _commit_poses(r, tmp_path, score, b"pose\n$$$$\n")
        write_pb_part(folder, PID, [(0, NAMES[0], 1, 1, "valid" if valid else "invalid", valid)])
    with Results(tmp_path / directory) as r:
        assert r.posebusters().pb_valid.tolist() == [True]
        assert r.best_scores().vina.tolist() == [-7]
        assert viz.table(r).vina.tolist() == [-7]
        assert workspace._listed(r, [PID], 1, None)[0].vina.tolist() == [-7]
        with r.duckdb() as con:
            assert con.execute("SELECT vina, pb_valid FROM pairs WHERE best_pocket > 0").fetchall() == [(-7, True)]
        (best,) = r.export(tmp_path / "out", what="best", fmt="csv")
        with open(best, newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["vina"]]
        assert [(float(row["vina"]), row["pb_status"]) for row in rows] == [(-7, "valid")]
    # Force the DuckDB sort path on the multi-mode fixture.
    large = tmp_path / directory / "many"
    shutil.copytree(res.path, large)
    other = tmp_path / "run1" / "many"
    shutil.copytree(res.path, other)
    with Results(other) as r:
        _commit_poses(r, tmp_path, -8, b"other\n$$$$\n")
    monkeypatch.setattr(results_mod, "_CSV_BATCH_SIZE", 2)
    with Results(large) as r:
        assert csv_rows(r.to_combined_csv(tmp_path / "all.csv")) == csv_rows(res.to_combined_csv(tmp_path / "ref.csv"))


def test_checked_pairs_snapshot_shared_with_cursors(res_copy, tmp_path):
    r = res_copy

    def replace(score, valid):
        _commit_poses(r, tmp_path, score, b"pose\n$$$$\n")
        write_pb_part(r.path, PID, [(0, NAMES[0], 1, 1, "valid" if valid else "invalid", valid)])

    replace(-7, True)
    query = "SELECT vina, pb_valid FROM pairs WHERE ligand_idx = 0"
    with r.duckdb() as con:
        assert con.execute(query).fetchall() == [(-7, True)]
        replace(-8, False)
        with r.duckdb() as fresh:
            assert fresh.execute(query).fetchall() == [(-8, False)]
        assert con.execute(query).fetchall() == [(-7, True)]
        for cursor in (con.cursor, con.duplicate):
            with cursor() as child:
                assert child.execute(query).fetchall() == [(-7, True)]
                assert child.execute("SELECT pb_valid FROM posebusters").fetchall() == [(True,)]


def test_duckdb_rejects_recommit_during_validation(res_copy, tmp_path, monkeypatch):
    write_pb_part(res_copy.path, PID, [(0, NAMES[0], 1, 1, "valid", True)])
    install = results_mod.pb.install

    def replace_after_checks(con, files, **kwargs):
        install(con, files, **kwargs)
        _commit_poses(res_copy, tmp_path, -8, b"new pose\n$$$$\n")

    monkeypatch.setattr(results_mod.pb, "install", replace_after_checks)
    with pytest.raises(OSError, match="changed while opening DuckDB"):
        res_copy.duckdb()


@pytest.mark.parametrize("first", ["block", "sdf", "export"])
def test_pose_reader_after_recommit(res_copy, tmp_path, first):
    """The same Results instance must read the committed file even when size and mtime match."""
    r = res_copy
    path = Path(r.path, "poses", f"{PID}.poses")
    original = _commit_poses(r, tmp_path, -7.0, b"old pose\n$$$$\n")
    assert r.pose_block(PID, 0, 1).encode() == original
    previous = r._readers[PID]
    before = path.stat()

    sdf = b"new pose\n$$$$\n"
    block = _commit_poses(r, tmp_path, -8.0, sdf)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert not os.path.samestat(before, after)
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    assert r.modes(PID)["affinity"].tolist() == [-8.0]
    if first == "sdf":
        assert r.top_sdf(PID, 0).encode() == sdf
    elif first == "export":
        exported, = r.export(tmp_path / "export", "best", "sdf", PID)
        assert Path(exported).read_bytes() == sdf
    assert r.pose_block(PID, 0, 1).encode() == block
    assert r.pose_model(PID, 0, 1, 1).encode() == pdbqt.model(block, 1)
    assert r.top_sdf(PID, 0).encode() == sdf
    assert previous.f.closed
    current = r._readers[PID]
    assert r.top_sdf(PID, 0).encode() == sdf and r._readers[PID] is current


def test_pose_reader_after_rewrite(res_copy, tmp_path):
    """A rewrite can keep the same inode and size while changing the contents."""
    r = res_copy
    path = Path(r.path, "poses", f"{PID}.poses")
    _commit_poses(r, tmp_path, -7.0, b"old pose\n$$$$\n")
    saved = tmp_path / "saved.poses"
    path.replace(saved)
    _commit_poses(r, tmp_path, -8.0, b"new pose\n$$$$\n")
    assert r.top_sdf(PID, 0) == "new pose\n$$$$\n"
    before = path.stat()
    shutil.copyfile(saved, path)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
    assert os.path.samestat(before, path.stat()) and before.st_size == path.stat().st_size
    assert r.top_sdf(PID, 0) == "old pose\n$$$$\n"


@pytest.mark.parametrize("missing", [True, False])
def test_pose_reader_recovers_after_failed_refresh(res_copy, tmp_path, monkeypatch, missing):
    r = res_copy
    path = Path(r.path, "poses", f"{PID}.poses")
    original = r.pose_block(PID, 0, 1)
    cached = r._readers[PID]
    backup = tmp_path / "original.poses"
    path.replace(backup)
    with monkeypatch.context() as patch:
        if not missing:
            shutil.copyfile(backup, path)

            def denied(path):
                raise PermissionError(path)

            patch.setattr(results_mod.posefile, "Reader", denied)
        with pytest.raises(FileNotFoundError if missing else PermissionError):
            r.top_sdf(PID, 0)
    assert cached.f.closed and PID not in r._readers and PID not in r._reader_signatures
    backup.replace(path)
    assert r.pose_block(PID, 0, 1) == original


@pytest.mark.parametrize("change", ["once", "always", "remove"])
def test_pose_reader_changed_during_open(res_copy, tmp_path, monkeypatch, change):
    r = res_copy
    path = Path(r.path, "poses", f"{PID}.poses")
    saved = tmp_path / "saved.poses"
    shutil.copyfile(path, saved)
    reader_type = results_mod.posefile.Reader
    opened = []

    def open_and_change(filename):
        reader = reader_type(filename)
        opened.append(reader)
        if change == "remove":
            path.unlink()
        elif change == "always" or len(opened) == 1:
            _commit_poses(r, tmp_path, -8.0, b"replacement\n$$$$\n")
        return reader

    with monkeypatch.context() as patch:
        patch.setattr(results_mod.posefile, "Reader", open_and_change)
        if change == "once":
            assert r.top_sdf(PID, 0) == "replacement\n$$$$\n"
            assert len(opened) == 2 and opened[0].f.closed and not opened[1].f.closed
            assert r._readers[PID] is opened[1]
        else:
            with pytest.raises(FileNotFoundError if change == "remove" else OSError):
                r.top_sdf(PID, 0)
            assert len(opened) == (1 if change == "remove" else 3)
            assert all(reader.f.closed for reader in opened)
            assert PID not in r._readers and PID not in r._reader_signatures
    saved.replace(path)
    with reader_type(path) as check:
        assert r.pose_block(PID, 0, 1).encode() == check.modes(0, 1)


def test_open_pose_files_are_bounded(two_proteins, monkeypatch):
    monkeypatch.setattr(results_mod, "MAX_OPEN_POSE_FILES", 1)
    r = two_proteins
    r.close()
    r.pose_block(PID, "molecule2", 1)
    first = r._readers[PID]
    r.top_sdf(PID, "molecule2")
    assert r._readers[PID] is first
    r.pose_block(PID2, "molecule2", 1)
    second = r._readers[PID2]
    assert list(r._readers) == [PID2] and first.f.closed
    assert set(r._reader_signatures) == {PID2}
    r.close()
    assert second.f.closed and r._readers == {} and r._reader_signatures == {}
    assert r.pose_block(PID, "molecule2", 1)


# --- combined_results.csv and exports ------------------------------------------------------------------------------

def test_combined_csv_reproduces_fixture(res, real_run, tmp_path):
    path = res.to_combined_csv(tmp_path / "sub" / "combined_results.csv")
    assert path == str(tmp_path / "sub" / "combined_results.csv")
    header, rows = csv_rows(path)
    expected_header, expected = csv_rows(real_run.combined_csv)
    assert header == expected_header == list(COMBINED_COLUMNS)
    assert rows == expected  # same text, so the same values
    assert not [p for p in (tmp_path / "sub").iterdir() if ".tmp-" in p.name]


def test_combined_csv_without_smiles(real_run, tmp_path):
    with Results(import_legacy(str(real_run.root), str(tmp_path / "results"))) as r:
        assert csv_rows(r.to_combined_csv(tmp_path / "c.csv")) == csv_rows(real_run.combined_csv)


def test_csv_exports_use_lf(res, real_run, tmp_path):
    combined = Path(res.to_combined_csv(tmp_path / "c.csv"))
    assert b"\r" not in combined.read_bytes()
    assert csv_rows(combined) == csv_rows(real_run.combined_csv)
    (best,) = res.export(tmp_path / "out", "best", "csv")
    assert b"\r" not in Path(best).read_bytes() and len(csv_rows(best)[1]) == 3


def test_short_floats():
    values = np.array([-5.2, 0.0, -4.0, 3.551, 9.882, -12.3, 1234.567], dtype=np.float32)
    assert short_floats(values).tolist() == [-5.2, 0.0, -4.0, 3.551, 9.882, -12.3, 1234.567]
    assert np.isnan(short_floats([np.nan])[0])


@pytest.mark.parametrize("fmt", ["pdbqt", "sdf"])
@pytest.mark.parametrize("what", ["best", "all"])
def test_pose_export_streams_in_order(two_proteins, tmp_path, monkeypatch, fmt, what):
    """Reverse the ligand file and split every protein across batches, including a repeated selection."""
    root = tmp_path / "run=1"
    shutil.copytree(two_proteins.path, root)
    ligands = root / "tables" / "ligands.parquet"
    rows = pq.read_table(ligands, partitioning=None).to_pylist()[::-1]
    tables.write_table(rows, tables.LIGANDS, ligands)
    table = "pairs" if what == "best" else "pocket_runs"
    for path in (root / "tables" / table).glob("*.parquet"):
        pq.write_table(pq.read_table(path, partitioning=None), path, row_group_size=1)

    def contents(files, folder):
        return [(Path(f).relative_to(folder), Path(f).read_bytes()) for f in files]

    first, second = tmp_path / "first", tmp_path / "second"
    expected = contents(two_proteins.export(first, what, fmt, PID), first)
    other = contents(two_proteins.export(second, what, fmt, PID2), second)
    reads, sizes = [], []
    read, batches = pq.read_table, pq.ParquetFile.iter_batches

    def track(path, **kwargs):
        reads.append((Path(path).name, kwargs["columns"]))
        return read(path, **kwargs)

    def stream(part, **kwargs):
        for batch in batches(part, **kwargs):
            sizes.append(len(batch))
            yield batch

    monkeypatch.setattr(pq, "read_table", track)
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", stream)
    monkeypatch.setattr(results_mod, "_POSE_BATCH_SIZE", 2)
    with Results(root) as r:
        out = tmp_path / "out"
        actual = r.export(out, what, fmt, iter([PID, PID2, PID]))
        assert contents(actual, out) == expected + other + expected
        columns = ["ligand_idx", "ligand_id"]
        if (what, fmt) == ("all", "sdf"):
            columns.append("smiles_docked")
        assert reads == [("ligands.parquet", columns)]
        assert max(sizes) <= 2 and sum(sizes) == (9 if what == "best" else 18)
        assert r._ligand_index is None
        reads.clear()
        assert r.export(out, what, fmt, []) == [] and not reads


def test_pose_export_rejects_duplicate_ligand_indices(res_copy, tmp_path):
    path = Path(res_copy.path, "tables", "ligands.parquet")
    rows = pq.read_table(path).to_pylist()
    rows[1]["ligand_idx"] = rows[0]["ligand_idx"]
    tables.write_table(rows, tables.LIGANDS, path)
    with pytest.raises(ValueError, match="one ligand per ligand_idx"):
        res_copy.export(tmp_path / "out", "all", "pdbqt")
    assert not list((tmp_path / "out").rglob("*.pdbqt"))


def test_export_pdbqt(res, real_run, tmp_path):
    out = tmp_path / "out"
    written = res.export(out, "all", "pdbqt")
    assert len(written) == 4
    for name in real_run.docked:
        for k in real_run.pockets:
            path = out / PID / f"{PID}-pocket{k}-{name}_out.pdbqt"
            assert str(path) in written and path.read_bytes() == real_run.output(name, k).read_bytes()
    best = res.export(out, "best", "pdbqt")
    pairs = res.pairs(PID).set_index("ligand_id")
    assert len(best) == 2
    for name in real_run.docked:
        k, mode = int(pairs.loc[name, "best_pocket"]), int(pairs.loc[name, "best_mode"])
        path = out / PID / f"{PID}-pocket{k}-{name}_best.pdbqt"
        assert path.read_bytes() == pdbqt.model(real_run.output(name, k).read_bytes(), mode)


def test_export_sdf(res, real_run, tmp_path):
    out = tmp_path / "out"
    best = res.export(out, "best", "sdf")
    pairs = res.pairs(PID).set_index("ligand_id")
    assert len(best) == 2
    for name in real_run.docked:
        path = out / PID / f"{PID}-pocket{pairs.loc[name, 'best_pocket']}-{name}_best.sdf"
        assert path.read_text() == res.top_sdf(PID, name)
    every = res.export(out, "all", "sdf", protein=PID)
    assert len(every) == 4
    smiles = real_run.smiles()
    for name in real_run.docked:
        for k in real_run.pockets:
            mols = sdf_records((out / PID / f"{PID}-pocket{k}-{name}_out.sdf").read_bytes())
            assert len(mols) == real_run.n_modes
            assert [m.GetProp("mode") for m in mols] == [str(q) for q in range(1, real_run.n_modes + 1)]
            assert {m.GetProp("ligand_idx") for m in mols} == {str(NAMES.index(name))}
            assert all(convert.same_molecule(m, smiles[name]) for m in mols)
            scores = [float(m.GetProp("affinity")) for m in mols]
            assert scores == [rec.affinity for rec in pdbqt.parse_modes(real_run.output(name, k).read_bytes())]


def test_export_sdf_all_without_smiles(real_run, tmp_path, caplog):
    with Results(import_legacy(str(real_run.root), str(tmp_path / "results"))) as r, \
            caplog.at_level(logging.WARNING, logger="pocketvina.io.results"):
        assert r.export(tmp_path / "out", "best", "sdf") == []
        assert r.export(tmp_path / "out", "all", "sdf") == []
    assert "no SMILES" in caplog.text


def test_export_csv(res, real_run, tmp_path):
    (combined,) = res.export(tmp_path / "out", "all", "csv")
    assert combined == str(tmp_path / "out" / "combined_results.csv")
    assert csv_rows(combined) == csv_rows(real_run.combined_csv)
    (best,) = res.export(tmp_path / "out", "best", "csv")
    header, rows = csv_rows(best)
    assert header == list(results_mod.BEST_COLUMNS)
    assert rows == sorted([
        [PID, "0", "molecule2", "-6.3", "2", "1", "0.0", "0.0", "ok", ""],
        [PID, "1", "molecule5", "-5.2", "1", "1", "0.0", "0.0", "ok", ""],
        [PID, "2", "molecule10", "", "", "", "", "", "no_pose", ""],
    ])


@pytest.mark.parametrize("what, filename, columns", [
    ("best", "best_poses.csv", results_mod.BEST_COLUMNS),
    ("all", "combined_results.csv", COMBINED_COLUMNS),
])
def test_csv_streams_batches_in_protein_order(two_proteins, tmp_path, monkeypatch, what, filename, columns):
    r = two_proteins
    first, = r.export(tmp_path / "first", what, "csv", PID)
    second, = r.export(tmp_path / "second", what, "csv", PID2)
    header = (",".join(columns) + "\n").encode()
    expected = header + b"".join(Path(f).read_bytes().removeprefix(header) for f in (first, second, first))
    writes = []
    owner, method = (results_mod, "_write_best_batch") if what == "best" else (pd.DataFrame, "to_csv")
    original = getattr(owner, method)

    def track(frame, file, **kwargs):
        writes.append(len(frame))
        return original(frame, file, **kwargs)

    monkeypatch.setattr(results_mod, "_CSV_BATCH_SIZE", 2)
    monkeypatch.setattr(owner, method, track)
    path, = r.export(tmp_path, what, "csv", iter([PID, PID2, PID]))
    assert path == str(tmp_path / filename)
    assert Path(path).read_bytes() == expected
    assert max(writes) <= 2 and sum(writes) == (9 if what == "best" else 108)
    r.export(tmp_path, what, "csv", [])
    assert Path(path).read_bytes() == header


@pytest.mark.parametrize("what, filename", [("best", "best_poses.csv"), ("all", "combined_results.csv")])
@pytest.mark.parametrize("failure", ["write", "replace"])
def test_csv_failure_keeps_destination(two_proteins, tmp_path, monkeypatch, what, filename, failure):
    out = tmp_path / "export"
    out.mkdir()
    target = out / filename
    target.write_bytes(b"previous export\n")
    target.chmod(0o600)
    owner, method = (results_mod, "_write_best_batch") if what == "best" else (pd.DataFrame, "to_csv")
    original = getattr(owner, method)

    def fail_write(frame, file, **kwargs):
        original(frame, file, **kwargs)
        raise OSError("injected write failure")

    def fail_replace(src, dst):
        assert Path(src).parent == out and Path(dst) == target
        assert Path(src).read_bytes().endswith(b"\n")
        raise OSError("injected replace failure")

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(owner, method, fail_write)
        else:
            patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match=f"injected {failure} failure"):
            two_proteins.export(out, what, "csv")
    assert target.read_bytes() == b"previous export\n"
    assert list(out.iterdir()) == [target]
    two_proteins.export(out, what, "csv")
    assert target.read_bytes() != b"previous export\n"
    assert target.stat().st_mode & 0o777 == 0o600


def test_best_csv_matches_dataframe_format(res_copy, tmp_path, monkeypatch):
    """Keep the original CSV bytes for missing fields, short decimals and quoted identifiers."""
    path = Path(res_copy.path, "tables", "pairs", f"{PID}.parquet")
    rows = pq.read_table(path).to_pylist()
    rows[0].update(ligand_id='α, "quoted"\nline two', vina=-5.2, rmsd_lb=-0.0, rmsd_ub=1e-6)
    rows[1].update(ligand_id="001", vina=-4.0, rmsd_lb=0.0, rmsd_ub=1234.567, pb_status="timeout")
    rows[2].update(best_pocket=-1, best_mode=0, vina=np.nan, rmsd_lb=np.nan, rmsd_ub=np.nan)
    tables.write_table(rows, tables.PAIRS, path)
    expected = res_copy.pairs(PID, columns=list(results_mod.BEST_COLUMNS))
    for col in ("vina", "rmsd_lb", "rmsd_ub"):
        expected[col] = short_floats(expected[col])
    for col in ("best_pocket", "best_mode"):
        expected[col] = expected[col].astype("Int64").mask(expected[col] < 1)
    monkeypatch.setattr(results_mod, "_CSV_BATCH_SIZE", 2)
    dest, = res_copy.export(tmp_path, fmt="csv")
    assert Path(dest).read_bytes() == expected.to_csv(index=False, lineterminator="\n").encode()


def test_best_csv_preserves_check_order_and_quoting(res_copy, tmp_path, monkeypatch):
    path = Path(res_copy.path, "tables", "pairs", f"{PID}.parquet")
    pairs = pq.read_table(path).to_pylist()
    name = 'ligand, "α"\nline two'
    ligands = path.parent.parent / "ligands.parquet"
    rows = pq.read_table(ligands).to_pylist()
    rows[0]["ligand_id"] = name
    tables.write_table(rows, tables.LIGANDS, ligands)
    pairs[0]["ligand_id"] = name
    pairs[1]["pb_status"] = "timeout"
    tables.write_table(pairs[::-1], tables.PAIRS, path)
    write_pb_part(res_copy.path, PID, [(0, name, 2, 1, "invalid", False), (0, name, 2, 1, "invalid", False),
                                       (1, "molecule5", 2, 1, "valid", True)])
    monkeypatch.setattr(results_mod, "_CSV_BATCH_SIZE", 1)
    dest, = res_copy.export(tmp_path, fmt="csv")
    with open(dest, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [row["ligand_id"] for row in rows] == ["molecule10", "molecule5", name]
    assert [row["pb_status"] for row in rows] == ["", "timeout", "invalid"]
    assert rows[-1]["vina"] == "-6.3" and rows[0]["best_pocket"] == ""


def test_ordered_batches_with_legacy_duckdb(monkeypatch):
    """DuckDB 1.3.2 relations expose fetch_arrow_reader, without to_arrow_reader or fetch_record_batch."""
    import duckdb

    relation = duckdb.DuckDBPyRelation
    reader = getattr(relation, "to_arrow_reader", None) or relation.fetch_arrow_reader
    monkeypatch.setattr(relation, "fetch_arrow_reader", reader, raising=False)
    monkeypatch.delattr(relation, "to_arrow_reader", raising=False)
    monkeypatch.delattr(relation, "fetch_record_batch", raising=False)
    monkeypatch.setattr(results_mod, "_CSV_BATCH_SIZE", 2)
    batches = list(results_mod._ordered_batches("SELECT i FROM range(5) t(i) ORDER BY i DESC"))
    assert [b.column(0).to_pylist() for b in batches] == [[4, 3], [2, 1], [0]]


def test_combined_csv_sorts_across_batches(res_copy, tmp_path, monkeypatch):
    root = Path(res_copy.path, "tables")
    part = root / "modes" / f"{PID}.parquet"
    rows = pq.read_table(part).to_pylist()[::-1]
    rows.append(dict(rows[0], affinity=-2.75))  # repeated sort key, preserve the order of the file
    tables.write_table(rows, tables.MODES, part)
    ligands = pq.read_table(root / "ligands.parquet").to_pylist()[::-1]
    tables.write_table(ligands, tables.LIGANDS, root / "ligands.parquet")
    expected = Path(res_copy.to_combined_csv(tmp_path / "small.csv")).read_bytes()
    monkeypatch.setattr(results_mod, "_CSV_BATCH_SIZE", 3)
    actual = Path(res_copy.to_combined_csv(tmp_path / "large.csv")).read_bytes()
    assert actual == expected
    parsed = list(csv.reader(io.StringIO(actual.decode())))[1:]
    assert parsed[-1][2] == "-2.75"
    assert [row[1] for row in parsed] == [NAMES[r["ligand_idx"]] for r in sorted(
        rows, key=lambda row: (row["pocket"], row["ligand_idx"], row["mode"]))]


def test_export_rejects(res, tmp_path):
    with pytest.raises(ValueError, match="what"):
        res.export(tmp_path, "top", "sdf")
    with pytest.raises(ValueError, match="fmt"):
        res.export(tmp_path, "best", "mol2")
    with pytest.raises(KeyError):
        res.export(tmp_path, "best", "sdf", protein="nope")


def test_export_file_names_are_safe(tmp_path):
    """Ligand ids that are not file names (a writer-made results dir, not an import)."""
    ids = ["a/b", "A/B", "..", "ok-1", "c_6", "C", "c"]  # "c" -> "c_6" is taken by ligand 4
    rd = ResultsDir(tmp_path / "results")
    rd.init_run({"source": "test"}, pd.DataFrame(dict(ligand_idx=range(len(ids)), ligand_id=ids, smiles_input="C",
                                                      prep_method="standard", status="ok")))
    ligand = ("ROOT\nATOM      1  C   UNK A   1       0.000   0.000   0.000  0.00  0.00    +0.000 C \n"
              "ENDROOT\nTORSDOF 0\n")
    with ProteinWriter("prot", len(ids), [1], 1, tmp_path / "tmp", {}) as w:
        for i, lig in enumerate(ids):
            w.add_run(i, lig, 1, fe.render_pdbqt(ligand, [(-5.0 - i, 0.0, 0.0)]).encode(), "ok")
        staged = w.finalize(lambda i, k, model: (b"x\n$$$$\n", "ok"))
        rd.commit("prot", staged, w.summary)
    with Results(rd.path) as r:
        written = r.export(tmp_path / "out", "all", "pdbqt")
        names = sorted(os.path.basename(p) for p in written)
        assert names == sorted(["prot-pocket1-a_b_out.pdbqt", "prot-pocket1-A_B_1_out.pdbqt",
                                "prot-pocket1-ligand2_out.pdbqt", "prot-pocket1-ok-1_out.pdbqt",
                                "prot-pocket1-c_6_out.pdbqt", "prot-pocket1-C_out.pdbqt",
                                "prot-pocket1-c_6_2_out.pdbqt"])
        assert len({n.lower() for n in names}) == len(ids) == len(os.listdir(tmp_path / "out" / "prot"))
        assert r.top_sdf("prot", "a/b") == "x\n$$$$\n"
        assert r.pose_block("prot", "..", 1).startswith("MODEL 1\nREMARK VINA RESULT:      -7.0")
        with pytest.raises(FileNotFoundError):
            r.structure("prot")


def test_export_file_names_of_long_ligand_ids(tmp_path):
    """IUPAC-style ids longer than a file name allows (run_atlas docks them as L<idx> files, so it accepts them)."""
    long = "N-[2-(4-methylpiperazin-1-yl)ethyl]-" * 8
    ids = [long + "benzamide", long + "pyridine", "short"]  # the first two share their first MAX_STEM characters
    rd = ResultsDir(tmp_path / "results")
    rd.init_run({"source": "test"}, pd.DataFrame(dict(ligand_idx=range(len(ids)), ligand_id=ids, smiles_input="C",
                                                      prep_method="standard", status="ok")))
    ligand = ("ROOT\nATOM      1  C   UNK A   1       0.000   0.000   0.000  0.00  0.00    +0.000 C \n"
              "ENDROOT\nTORSDOF 0\n")
    with ProteinWriter("prot", len(ids), [1], 1, tmp_path / "tmp", {}) as w:
        for i, lig in enumerate(ids):
            w.add_run(i, lig, 1, fe.render_pdbqt(ligand, [(-5.0 - i, 0.0, 0.0)]).encode(), "ok")
        rd.commit("prot", w.finalize(lambda i, k, model: (b"x\n$$$$\n", "ok")), w.summary)
    with Results(rd.path) as r:
        names = [os.path.basename(p) for p in r.export(tmp_path / "out", "best", "pdbqt")]
        stem = results_mod._UNSAFE_CHARS.sub("_", long)[:results_mod.MAX_STEM]
        assert sorted(names) == sorted([f"prot-pocket1-{stem}_best.pdbqt", f"prot-pocket1-{stem}_1_best.pdbqt",
                                        "prot-pocket1-short_best.pdbqt"])
        assert len(r.export(tmp_path / "out", "best", "sdf")) == 3


def test_posebusters_conflict_outside_display_and_csv_atomicity(res_copy, tmp_path):
    from pocketvina import viz, workspace

    # The second ligand is below the display limit. Only its diagnostic text differs.
    part = write_pb_part(res_copy.path, PID, [(0, "molecule2", 2, 1, "valid", True),
                                             (1, "molecule5", 1, 1, "error", None)])
    rows = pq.read_table(part).to_pylist()
    with res_copy.duckdb() as previous:
        tables.write_table([*rows, dict(rows[1], error="different")], tables.POSEBUSTERS, part)
        assert previous.execute("SELECT count(*) FROM posebusters").fetchone() == (2,)
    original = part.read_bytes()
    output = tmp_path / "best_poses.csv"
    output.write_bytes(b"existing export")
    for read in (lambda: res_copy.posebusters(columns=["pb_status"]), lambda: res_copy.table("posebusters"),
                 lambda: res_copy.pairs(columns=["pb_valid"]), res_copy.duckdb,
                 lambda: viz.table(res_copy, top=1), lambda: workspace.workspace_data(res_copy, max_ligands=1),
                 lambda: res_copy.export(tmp_path, what="best", fmt="csv")):
        with pytest.raises(PoseBustersIntegrityError, match="conflicting-records") as exc:
            read()
        assert exc.value.key == (PID, 1, 1, 1)
    assert part.read_bytes() == original and output.read_bytes() == b"existing export"
    assert len(res_copy.pairs(columns=["ligand_idx"])) == 3
    assert len(res_copy.best_scores(top=1)) == 1
    assert res_copy.posebusters_checks(PID) == []
    old = pq.read_table(part).replace_schema_metadata({results_mod.PB_POSES_META: b"old"})
    pq.write_table(old, part)
    assert res_copy.table("posebusters").empty and res_copy.posebusters().empty
    assert "pb_valid" not in res_copy.pairs()


def test_posebusters_misplaced_row_cannot_hide_behind_valid_copy(res_copy):
    part = write_pb_part(res_copy.path, PID, [(0, "molecule2", 2, 1, "valid", True)])
    row, = pq.read_table(part).to_pylist()
    tables.write_table([row, dict(row, protein_id=PID2)], tables.POSEBUSTERS, part)
    with pytest.raises(PoseBustersIntegrityError, match="wrong-owner") as exc:
        res_copy.posebusters(columns=[])
    assert exc.value.key == (PID2, 0, 2, 1) and exc.value.protein == PID


def test_wrong_ligand_check_cannot_validate_another_ligand(res_copy, tmp_path):
    """Old check files can lack a pose checksum. A reused index must still identify the same ligand."""
    from pocketvina import bust, viz, workspace

    part = write_pb_part(res_copy.path, PID, [(0, NAMES[1], 2, 1, "valid", True)])
    original = part.read_bytes()
    target = tmp_path / "best_poses.csv"
    target.write_bytes(b"previous")
    for read in (lambda: res_copy.posebusters(columns=["pb_status"]), lambda: res_copy.pairs(columns=["pb_valid"]),
                 res_copy.duckdb, lambda: viz.table(res_copy), lambda: workspace.workspace_data(res_copy),
                 lambda: res_copy.export(tmp_path, fmt="csv"), lambda: bust.bust_results(res_copy.path)):
        with pytest.raises(PoseBustersIntegrityError, match="wrong-ligand") as exc:
            read()
        assert exc.value.key == (PID, 0, 2, 1)
    assert part.read_bytes() == original and target.read_bytes() == b"previous"
    assert len(res_copy.best_scores()) == 2


@pytest.mark.parametrize("reader", ["pairs", "viz", "csv", "workspace"])
def test_checked_reads_reject_recommit(res_copy, tmp_path, monkeypatch, reader):
    from pocketvina import viz, workspace

    def replace(score, valid):
        _commit_poses(res_copy, tmp_path, score, b"pose\n$$$$\n")
        write_pb_part(res_copy.path, PID, [(0, NAMES[0], 1, 1, "valid" if valid else "invalid", valid)])

    replace(-7, True)
    target = tmp_path / "best_poses.csv"
    target.write_bytes(b"previous")
    if reader == "pairs":
        owner, method = res_copy, "table"
    elif reader == "workspace":
        owner, method = workspace, "_listed"
    else:
        owner, method = results_mod.pb, "install"
    original = getattr(owner, method)

    def recommit(*args, **kwargs):
        result = original(*args, **kwargs)
        monkeypatch.setattr(owner, method, original)
        replace(-8, False)
        return result

    monkeypatch.setattr(owner, method, recommit)
    read = {"pairs": res_copy.pairs, "viz": lambda: viz.table(res_copy),
            "csv": lambda: res_copy.export(tmp_path, fmt="csv"),
            "workspace": lambda: workspace.workspace_data(res_copy)}[reader]
    with pytest.raises(OSError, match="results changed"):
        read()
    assert target.read_bytes() == b"previous"
    assert viz.table(res_copy).pb_valid.tolist() == [False]


def test_checked_duckdb_keeps_ligands_with_pairs(res_copy):
    write_pb_part(res_copy.path, PID, [(0, NAMES[0], 2, 1, "valid", True)])
    path = Path(res_copy.path, "tables", "ligands.parquet")
    query = "SELECT p.ligand_id, l.ligand_id FROM pairs p JOIN ligands l USING (ligand_idx) WHERE pb_valid"
    with res_copy.duckdb() as con:
        rows = pq.read_table(path).to_pylist()
        rows[0]["ligand_id"], rows[1]["ligand_id"] = NAMES[1], NAMES[0]
        tables.write_table(rows, tables.LIGANDS, path)
        for db in (con, con.cursor(), con.duplicate()):
            assert db.execute(query).fetchall() == [(NAMES[0], NAMES[0])]


def test_old_selection_cannot_reopen_replaced_protein(res_copy, tmp_path):
    selection = res_copy.select(PID, NAMES[0])
    _commit_poses(res_copy, tmp_path, -8, b"pose\n$$$$\n")
    for read in (lambda: selection.show(path=tmp_path / "page.html"), lambda: selection.export_protein(tmp_path),
                 lambda: selection.export(tmp_path / "pair.sdf", protein=True)):
        with pytest.raises(OSError, match="select again"):
            read()
    assert not (tmp_path / "page.html").exists() and not (tmp_path / "pair.sdf").exists()
    assert Path(selection.export(tmp_path / "poses.pdbqt", fmt="pdbqt")).is_file()


def test_combined_csv_rejects_replaced_ligands(res_copy, tmp_path, monkeypatch):
    path = Path(res_copy.path, "tables", "ligands.parquet")
    target = tmp_path / "combined.csv"
    target.write_bytes(b"previous")
    original = results_mod._mode_batches

    def change_ligands(part):
        rows = pq.read_table(path).to_pylist()
        rows[0]["ligand_id"], rows[1]["ligand_id"] = NAMES[1], NAMES[0]
        tables.write_table(rows, tables.LIGANDS, path)
        yield from original(part)

    monkeypatch.setattr(results_mod, "_mode_batches", change_ligands)
    with pytest.raises(OSError, match="results changed"):
        res_copy.to_combined_csv(target)
    assert target.read_bytes() == b"previous"


@pytest.mark.parametrize("what,fmt", [("best", "sdf"), ("best", "pdbqt"), ("all", "sdf"), ("all", "pdbqt")])
def test_pose_export_rejects_recommit_before_table_open(res_copy, tmp_path, monkeypatch, what, fmt):
    original = res_copy._reader

    def replace_before_open(pid):
        _commit_poses(res_copy, tmp_path, -8, b"pose\n$$$$\n")
        return original(pid)

    monkeypatch.setattr(res_copy, "_reader", replace_before_open)
    out = tmp_path / "out"
    with pytest.raises(OSError, match="results changed"):
        res_copy.export(out, what, fmt)
    assert not list(out.rglob(f"*.{fmt}"))


def test_workspace_requires_selection_from_current_run(res_copy, res, tmp_path):
    from pocketvina import workspace

    selection = res_copy.select(PID, NAMES[0])
    with pytest.raises(ValueError, match="different results"):
        workspace.workspace_data(res, selection=selection)
    ligands = Path(res_copy.path, "tables", "ligands.parquet")
    rows = pq.read_table(ligands).to_pylist()
    rows[0]["ligand_id"], rows[1]["ligand_id"] = NAMES[1], NAMES[0]
    tables.write_table(rows, tables.LIGANDS, ligands)
    with pytest.raises(OSError, match="select again"):
        workspace.workspace_data(res_copy, selection=selection)
    with pytest.raises(OSError, match="select again"):
        workspace.show(res_copy, selection=selection, path=tmp_path / "page.html")
    assert not (tmp_path / "page.html").exists()


def test_csv_export_preserves_symlink(res_copy, tmp_path):
    target = tmp_path / "original.csv"
    target.write_bytes(b"old")
    link = tmp_path / "best_poses.csv"
    link.symlink_to(target.name)
    assert res_copy.export(tmp_path, fmt="csv") == [str(link)]
    assert link.is_symlink() and len(pd.read_csv(target)) == 3


def test_csv_target_does_not_replace_pipes(tmp_path):
    pipe = tmp_path / "output.csv"
    os.mkfifo(pipe)
    assert results_mod._csv_target(pipe) == (pipe, None)


@pytest.mark.parametrize("threads", [1, 8])
def test_duckdb_bounds_snapshot_threads_only(res_copy, monkeypatch, threads):
    """Limit parallel buffers while building the snapshot. Leave the user's query settings intact."""
    import duckdb

    write_pb_part(res_copy.path, PID, [(0, NAMES[0], 2, 1, "valid", True)])
    connect, install = duckdb.connect, results_mod.pb.install
    setting = "SELECT current_setting('threads')"
    during = []

    def observe(con, *args, **kwargs):
        during.append(con.execute(setting).fetchall()[0][0])
        return install(con, *args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", lambda: connect(config={"threads": threads}))
    monkeypatch.setattr(results_mod.pb, "install", observe)
    with res_copy.duckdb() as con:
        assert during == [min(threads, 4)]
        assert con.execute(setting).fetchall() == [(threads,)]
        with con.cursor() as child:
            assert child.execute(setting).fetchall() == [(threads,)]


@pytest.mark.parametrize("method", ["pose_block", "pose_model", "top_sdf"])
def test_pose_lookup_rejects_ligands_replaced_during_lookup(res_copy, monkeypatch, method):
    """A forced change of ligand order revokes the protein commit but leaves its pose file on disk."""
    r = res_copy
    original = r.ligand_idx
    rows = r.ligands().to_dict("records")
    rows[0]["ligand_id"], rows[1]["ligand_id"] = NAMES[1], NAMES[0]

    def change_run(ligand):
        monkeypatch.setattr(r, "ligand_idx", original)
        r._dir.init_run(r.manifest()["params"], rows, force=True)
        assert not r.proteins()
        return original(ligand)

    monkeypatch.setattr(r, "ligand_idx", change_run)
    args = {"pose_block": (2,), "pose_model": (2, 1), "top_sdf": ()}[method]
    with pytest.raises(OSError, match="changed"):
        getattr(r, method)(PID, NAMES[1], *args)
    with pytest.raises(KeyError, match="not docked"):
        getattr(r, method)(PID, NAMES[1], *args)
