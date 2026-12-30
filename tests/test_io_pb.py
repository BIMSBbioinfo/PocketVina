"""Integrity checks for the stored PoseBusters schema. No chemistry or engine is required."""
import math

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pocketvina.io import pb, tables

SCHEMA = tables.POSEBUSTERS.with_metadata({b"pocketvina.pb_checks": b'["test"]'})
ROW = dict(protein_id="p", ligand_idx=2, ligand_id="item", pocket=1, mode=3, pb_config="dock",
           pb_version="test", pb_status="valid", pb_valid=True, pb_mask=1, pb_na_mask=0)


@pytest.mark.parametrize("column,value", [
    ("uniprot", "id"), ("ligand_id", "Item"), ("pb_config", "other"), ("pb_version", "test2"),
    ("pb_status", "invalid"), ("pb_valid", None), ("pb_mask", 3), ("pb_na_mask", 2),
    ("failed_checks", "x"), ("n_heavy_docked", 12), ("runtime_s", 0.125), ("error", " "),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_conflicting_checks_include_unrequested_fields(tmp_path, column, value, reverse):
    path = tmp_path / "p.parquet"
    rows = [ROW, dict(ROW, **{column: value})]
    if reverse:
        rows.reverse()
    table = tables.to_arrow(rows, SCHEMA)
    pq.write_table(table, path, row_group_size=1)
    original = path.read_bytes()
    for check in (lambda: pb.normalize(table, SCHEMA, "p", path), lambda: pb.read([path], ["ligand_idx"])):
        with pytest.raises(pb.PoseBustersIntegrityError, match="conflicting-records") as exc:
            check()
        assert exc.value.key == ("p", 2, 1, 3) and exc.value.protein == "p"
        assert exc.value.path == str(path) and "--overwrite" in str(exc.value)
    assert path.read_bytes() == original


def test_identical_checks_retain_types_metadata_and_order(tmp_path):
    folder = tmp_path / "user's run=1"
    folder.mkdir()
    path = folder / "p.parquet"
    other = folder / "q.parquet"
    missing = dict(ROW, ligand_idx=0, pocket=-1, mode=-1, pb_status="no_pose", pb_valid=None)
    rows = [ROW, missing, ROW, dict(ROW, mode=2), missing]
    original = tables.to_arrow(rows, SCHEMA)
    pq.write_table(original, path, row_group_size=2)
    tables.write_table([dict(ROW, protein_id="q")], SCHEMA, other)
    normalized = pb.normalize(original, SCHEMA, "p", path)
    assert normalized.equals(original.take([0, 1, 3]), check_metadata=True)
    data = pb.read([other, path, path])
    assert data.protein_id.tolist() == ["q", "p", "p", "p"]
    assert data["mode"].tolist() == [3, 3, -1, 2]
    assert data.error.dtype == object and data.error.tolist() == [None] * 4
    assert pb.read([path], []).shape == (3, 0)
    assert pb.read([path], ["mode", "pb_valid"]).pb_valid.tolist() == [True, None, True]
    empty = SCHEMA.empty_table()
    pq.write_table(empty, path)
    assert pb.normalize(empty, SCHEMA, "p", path).equals(empty, check_metadata=True)
    assert list(pb.read([path]).columns) == SCHEMA.names


def test_runtime_equality_uses_declared_type_and_distinguishes_null(tmp_path):
    path = tmp_path / "p.parquet"
    data = tables.to_arrow([ROW, ROW], SCHEMA)
    for left, right in [(1.0, 1.0 + 1e-9), (math.nan, math.nan), (math.nan, None), (1.0, 1.00001)]:
        table = data.set_column(SCHEMA.get_field_index("runtime_s"), "runtime_s",
                                pa.array([left, right], type=pa.float64()))
        pq.write_table(table, path)
        if right is None or right == 1.00001:
            with pytest.raises(pb.PoseBustersIntegrityError):
                pb.normalize(table, SCHEMA, "p", path)
            with pytest.raises(pb.PoseBustersIntegrityError):
                pb.read([path], [])
        else:
            result = pb.normalize(table, SCHEMA, "p", path)
            assert result.schema.equals(SCHEMA, check_metadata=True)
            assert len(result) == len(pb.read([path])) == 1


@pytest.mark.parametrize("column,value", [
    ("pb_status", None), ("ligand_idx", 1.5), ("pb_mask", 1.1), ("ligand_idx", "1.5"),
    ("pb_mask", "1.1"), ("mode", 256.0),
])
def test_bad_value_cannot_hide_behind_projection_or_rounding(tmp_path, column, value):
    path = tmp_path / "p.parquet"
    data = tables.to_arrow([ROW], SCHEMA)
    dtype = pa.string() if value is None or isinstance(value, str) else pa.float64()
    replacement = pa.array([value], type=dtype)
    pq.write_table(data.set_column(SCHEMA.get_field_index(column), column, replacement), path)
    with pytest.raises(pb.PoseBustersIntegrityError, match="invalid-record"):
        pb.read([path], ["ligand_id"])
