"""Files CSV identity regression tests. All records and engine outputs are synthetic."""
import csv
import json
from pathlib import Path

import pytest

from pocketvina import PocketVinaConfig, PocketVinaGPU, engine
from pocketvina.main import P2RankProcessor
from pocketvina.pdbqt import engine_output_name

COLUMNS = ["protein", "molecule_name", "affinity (kcal/mol)", "dist from rmsd l.b.",
           "dist from rmsd u.b.", "mode", "pocket rank"]


def mode(rank, number=1):
    return dict(zip(COLUMNS[2:], [-3.5, 0.1, 0.2, number, rank], strict=True))


def read_table(path):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        assert reader.fieldnames == COLUMNS
        return rows


@pytest.fixture
def make(tmp_path, monkeypatch):
    folder = tmp_path / "out"
    ligands = tmp_path / "ligands.csv"
    ligands.write_text("molecule_name,smiles\nunused,CCO\n")
    proteins = tmp_path / "proteins.txt"
    proteins.write_text("db,id\nPDB,MOCK\n")
    pockets = "rank,center_x,center_y,center_z\n1,0,0,0\n2,1,1,1\n"
    db = tmp_path / "PDB_conservation"
    for name in ("structures", "pockets"):
        (db / name).mkdir(parents=True)
    (db / "structures/pdbMOCK_filtered.pdbqt").write_text("synthetic")
    (db / "pockets/pdbMOCK.ent.gz_predictions.csv").write_text(pockets)

    def fake_proteins(processor, path):
        (Path(processor.structures_dir) / "MOCK.pdbqt").write_text("synthetic")
        (Path(processor.pockets_dir) / "MOCK.csv").write_text(pockets)
        return {"MOCK.pdb": True}

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected engine or external process")

    monkeypatch.setattr(P2RankProcessor, "process_file_list", fake_proteins)
    monkeypatch.setattr(engine, "run_engine", forbidden)
    monkeypatch.setattr(engine.subprocess, "Popen", forbidden)
    monkeypatch.setenv("POCKETVINA_KERNEL_CACHE", str(tmp_path / "cache"))

    def factory(direct=True):
        return PocketVinaGPU(PocketVinaConfig(
            smiles_file=ligands, output_dir=folder, seed=42, tmp_dir=tmp_path / "work",
            database_path=None if direct else tmp_path, protein_list=None if direct else proteins,
            protein_paths=proteins if direct else None))

    return factory


def batch(pv, names):
    directory = Path(pv.ligand_output_dir) / "batch_1"
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"synthetic")


def install_fake(monkeypatch, issue=None):
    def fake(config, **kwargs):
        fields = dict(line.split(" = ", 1) for line in Path(config).read_text().splitlines())
        rank = int(fields["pocket_rank"])
        source = Path(fields["ligand_directory"])
        output = Path(str(source) + "_out")
        output.mkdir(exist_ok=True)
        for file in source.iterdir():
            stem = engine_output_name(fields["receptor"], rank, file.name).removesuffix(".pdbqt")
            key = stem + "-results"
            if issue == "wrong_key":
                key += "-wrong"
            rows = [mode(3 if issue == "rank" else rank, n) for n in (1, 2)]
            (output / (stem + ".json")).write_text(json.dumps({key: rows}))
        return engine.EngineResult(0, 0.0, "", timed_out=issue == "timeout" and rank == 2)

    monkeypatch.setattr(engine, "run_engine", fake)


@pytest.mark.parametrize("direct", [True, False])
def test_distinct_identities_survive_csv(make, monkeypatch, direct):
    pv = make(direct)
    ids = ["state-1", "state-1-results", "state-1_cleaned_out", "x-pocket1-y", "001", "NA",
           "x.pdbqt1", "α,\"quoted", "x_cleaned"]
    batch(pv, [name + "_cleaned.pdbqt" for name in ids] + ["prebuilt.pdbqt"])
    install_fake(monkeypatch)
    pv.execute_docking()
    rows = read_table(Path(pv.ligand_output_dir) / "combined_results.csv")
    expected = [(f"MOCK-pocket{k}" if direct else "pdbMOCK", name, str(k), str(n))
                for k in (1, 2) for name in ids + ["prebuilt"] for n in (1, 2)]
    assert sorted((r["protein"], r["molecule_name"], r["pocket rank"], r["mode"]) for r in rows) == sorted(expected)


def test_timeout_and_failed_rerun_exclude_old_results(make, monkeypatch):
    pv = make()
    batch(pv, ["state-1-results_cleaned.pdbqt"])
    root = Path(pv.ligand_output_dir)
    install_fake(monkeypatch, "timeout")
    pv.execute_docking()
    assert [r["pocket rank"] for r in read_table(root / "combined_results.csv")] == ["1", "1"]
    monkeypatch.setattr(engine, "run_engine", lambda *args, **kwargs: engine.EngineResult(1, 0.0, ""))
    pv.execute_docking()
    assert read_table(root / "combined_results.csv") == []
    assert json.loads((root / "combined_results.json").read_text()) == []


@pytest.mark.parametrize("names", [("x.pdbqt", "x_cleaned.pdbqt"), ("x.pdbqt", "x.pdbqt1_cleaned.pdbqt")])
def test_prebuilt_batch_collision_rejected_before_execution(make, names):
    pv = make()
    batch(pv, names)
    with pytest.raises(ValueError, match="collide"):
        pv.execute_docking()


@pytest.mark.parametrize("issue", ["wrong_key", "rank"])
def test_mismatched_results_never_exported(make, monkeypatch, issue):
    pv = make()
    batch(pv, ["state-1_cleaned.pdbqt"])
    install_fake(monkeypatch, issue)
    with pytest.raises(ValueError, match="rank|result key"):
        pv.execute_docking()
    assert not list(Path(pv.ligand_output_dir).glob("combined_results.*"))


@pytest.mark.parametrize("direct", [True, False])
def test_legacy_json_preserves_identifiers_and_schema(make, direct):
    pv = make(direct=direct)
    src, dst = Path(pv.ligand_output_dir) / "legacy.json", Path(pv.ligand_output_dir) / "table.csv"
    ids = ["state-1", "state-1-results", "state-1_cleaned_out", "state-1_cleaned_out-results",
           "x-pocket99-y", "001", "1", "NA", "NULL", "nan", "a,b", "α\"β"]
    prefix = "A-results_cleaned_out_filtered"
    src.write_text(json.dumps([{f"{prefix}-pocket2-{name}_cleaned_out-results": [mode(2)]} for name in ids]))
    pv.json_to_csv(src, dst)
    with dst.open(newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        assert reader.fieldnames == COLUMNS
    assert [r["molecule_name"] for r in rows] == ids
    assert {r["protein"] for r in rows} == {prefix + "-pocket2" if direct else "A-results_cleaned_out"}


def test_in_place_split_preserves_text(make):
    pv = make(direct=True)
    path = Path(pv.ligand_output_dir) / "legacy.csv"
    path.write_text("complex,mode,pocket rank\nP-pocket1-001_cleaned_out-results,1,1\n"
                    "P-pocket1-NA_cleaned_out-results,2,1\nP-pocket1-x-pocket99-y_cleaned_out-results,3,1\n")
    pv.split_complex_column(path, path)
    with path.open(newline="") as f:
        assert list(csv.reader(f)) == [["protein", "molecule_name", "mode", "pocket rank"],
                                       ["P-pocket1", "001", "1", "1"], ["P-pocket1", "NA", "2", "1"],
                                       ["P-pocket1", "x-pocket99-y", "3", "1"]]


@pytest.mark.parametrize("kind", ["inplace", "json", "wrong_rank", "mixed", "unknown"])
def test_no_guessing_or_partial_legacy_write(make, kind):
    pv = make(direct=True)
    valid = "P-pocket1-state-1_cleaned_out-results"
    bad = "P-pocket1-x-pocket1-y_cleaned_out-results"
    src, dst = Path(pv.ligand_output_dir) / "old.json", Path(pv.ligand_output_dir) / "old.csv"
    if kind == "inplace":
        dst.write_text(f"complex,pocket rank\n{valid},1\n{bad},1\n")
    else:
        dst.write_bytes(b"untouched")
        broken = {"json": {bad: [mode(1)]}, "wrong_rank": {valid: [mode(2)]},
                  "unknown": {"unrecognized": [mode(1)]},
                  "mixed": {bad.replace("x-pocket1", "x-pocket2"): [mode(1), mode(2, 2)]}}
        src.write_text(json.dumps([{valid: [mode(1)]}, broken[kind]]))
    old = dst.read_bytes()
    with pytest.raises(ValueError):
        if kind == "inplace":
            pv.split_complex_column(dst, dst)
        else:
            pv.json_to_csv(src, dst)
    assert dst.read_bytes() == old


def test_empty_json_replaces_old_csv_with_header(make):
    pv = make(direct=False)
    src, dst = Path(pv.ligand_output_dir) / "empty.json", Path(pv.ligand_output_dir) / "previous.csv"
    src.write_text("[]")
    dst.write_text("obsolete")
    pv.json_to_csv(src, dst)
    with dst.open(newline="") as f:
        assert list(csv.reader(f)) == [COLUMNS]


@pytest.mark.parametrize("kind", ["json", "csv"])
@pytest.mark.parametrize("issue", ["duplicate", "alias"])
def test_legacy_conflict_preserves_previous_table(make, kind, issue):
    pv = make(direct=False)
    first = "A_filtered-pocket1-id_cleaned_out-results"
    second = first if issue == "duplicate" else "A-pocket1-id_cleaned_out-results"
    number = 1 if issue == "duplicate" else 2
    src = Path(pv.ligand_output_dir) / ("source." + kind)
    dst = Path(pv.ligand_output_dir) / "result.csv"
    dst.write_bytes(b"old")
    if kind == "json":
        src.write_text(json.dumps([{first: [mode(1)]}, {second: [mode(1, number)]}]))
        convert = pv.json_to_csv
    else:
        src.write_text(f"complex,mode,pocket rank\n{first},1,1\n{second},{number},1\n")
        convert = pv.split_complex_column
    with pytest.raises(ValueError, match="duplicate|collision"):
        convert(src, dst)
    assert dst.read_bytes() == b"old"


def test_duplicate_json_key_not_lost_before_conversion(make):
    pv = make(direct=False)
    source = Path(pv.ligand_output_dir) / "batch_1_out"
    source.mkdir()
    key = "P-pocket1-id_cleaned_out-results"
    (source / "mock.json").write_text('{"' + key + '":[],"' + key + '":[]}')
    dest = Path(pv.ligand_output_dir) / "combined_results.json"
    with pytest.raises(ValueError, match="duplicate key"):
        pv.combine_json_files(Path(pv.ligand_output_dir), dest)
    assert not dest.exists()


def test_database_legacy_split_retains_pocket_even_without_rank_column(make):
    pv = make(direct=False)
    path = Path(pv.ligand_output_dir) / "older.csv"
    path.write_text("complex,mode\nA_filtered-pocket1-id_cleaned_out-results,1\n"
                    "A_filtered-pocket2-id_cleaned_out-results,1\n")
    pv.split_complex_column(path, path)
    with path.open(newline="") as file:
        assert list(csv.reader(file)) == [["protein", "molecule_name", "mode", "pocket rank"],
                                         ["A", "id", "1", "1"], ["A", "id", "1", "2"]]


def test_cross_receptor_collision_stops_before_overwrite(make, monkeypatch):
    pv = make()
    batch(pv, ["B-pocket1-C_cleaned.pdbqt", "C_cleaned.pdbqt"])
    install_fake(monkeypatch)
    fake, calls = engine.run_engine, []

    def proteins(processor, path):
        for name in ("A", "A-pocket1-B"):
            (Path(processor.structures_dir) / (name + ".pdbqt")).write_text("synthetic")
            (Path(processor.pockets_dir) / (name + ".csv")).write_text("rank,center_x,center_y,center_z\n1,0,0,0\n")
        return {"A.pdb": True, "A-pocket1-B.pdb": True}

    def overwrite_then_timeout(config, **kwargs):
        calls.append(config)
        result = fake(config, **kwargs)
        return result if len(calls) == 1 else engine.EngineResult(1, 0.0, "", timed_out=True)

    monkeypatch.setattr(P2RankProcessor, "process_file_list", proteins)
    monkeypatch.setattr(engine, "run_engine", overwrite_then_timeout)
    with pytest.raises(ValueError, match="duplicate files result identity"):
        pv.execute_docking()
    assert len(calls) == 1
    assert not list(Path(pv.ligand_output_dir).glob("combined_results.*"))


def test_prebuilt_names_checked_as_written(make, monkeypatch):
    pv = make()
    batch(pv, ["x.pdbqt", "x_cleaned.pdbqt1_cleaned.pdbqt"])
    install_fake(monkeypatch)
    pv.execute_docking()
    rows = read_table(Path(pv.ligand_output_dir) / "combined_results.csv")
    assert {row["molecule_name"] for row in rows} == {"x", "x_cleaned.pdbqt1"}
