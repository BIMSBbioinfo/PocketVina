"""One current PoseBusters record per pose, shared by readers and the atomic writer."""
import glob
import os

import pyarrow as pa

from . import tables

PB_KEY = ("protein_id", "ligand_idx", "pocket", "mode")
PAIR_COLUMNS = [*PB_KEY, "pb_status", "pb_valid"]
_KEYS = ", ".join(PB_KEY)
_TYPES = {pa.string(): "VARCHAR", pa.int8(): "TINYINT", pa.int16(): "SMALLINT", pa.int32(): "INTEGER",
          pa.bool_(): "BOOLEAN", pa.float32(): "FLOAT"}


class PoseBustersIntegrityError(ValueError):
    """Stored checks disagree for a pose or belong to a different protein."""

    def __init__(self, category, protein, path, key):
        self.category, self.protein, self.path, self.key = category, protein, path, tuple(key)
        super().__init__(f"PoseBusters integrity [{category}] for protein {protein!r} in {path!r}, key {self.key!r}. "
                         "Recompute with pocketvina bust --results RESULTS --protein PROTEIN --overwrite "
                         "using the intended configuration and pose selection.")


def _collect(con, raw, params, parts, columns):
    """Group complete typed rows before projection. Keep the validated snapshot local to this connection."""
    fields = ", ".join(f"CAST({f.name} AS {_TYPES[f.type]}) AS {f.name}" for f in tables.POSEBUSTERS)
    projection = ", ".join(dict.fromkeys((*PB_KEY, *columns)))
    # Grouping compares NULLs equally and distinguishes a stored NaN from NULL. Ordinals restore input order
    # only after equality has been established. A replacement cannot change the data between check and use.
    con.execute(f"""
        CREATE TEMP TABLE _pb_records AS
        SELECT {projection}, _owner, first_row.part AS _part, first_row.pos AS _pos FROM (
            SELECT {fields}, _owner, min(struct_pack(part := _part, pos := _pos)) AS first_row
            FROM ({raw}) GROUP BY ALL
        )""", params)
    issue = con.execute(f"""
        SELECT min(_part) AS part_id, {_KEYS}, protein_id IS DISTINCT FROM _owner AS misplaced
        FROM _pb_records GROUP BY {_KEYS}, _owner
        HAVING misplaced OR count(*) > 1
        ORDER BY misplaced DESC, part_id, {_KEYS} LIMIT 1""").fetchone()
    if issue:
        part, *key, misplaced = issue
        owner, path = parts[part]
        raise PoseBustersIntegrityError("wrong-owner" if misplaced else "conflicting-records", owner, path, key)


def _load(con, files, columns):
    """Read each part once. Keep only the keys and requested fields after checking complete records."""
    parts = [(os.path.splitext(os.path.basename(f))[0], f) for f in dict.fromkeys(map(os.fspath, files))]
    names = tables.POSEBUSTERS.names if columns is None else [tables.POSEBUSTERS.field(c).name for c in columns]
    con.register("_pb_parts", pa.table({"_part": range(len(parts)), "_owner": [p for p, _ in parts],
                                        "_path": [f for _, f in parts]}))
    fields = ", ".join(f"r.{field.name}" for field in tables.POSEBUSTERS)
    raw = f"""SELECT {fields}, p._owner, p._part, r.file_row_number AS _pos
             FROM read_parquet(?, filename=true, file_row_number=true, union_by_name=true, hive_partitioning=false) r
             JOIN _pb_parts p ON r.filename = p._path"""
    # DuckDB expands globs even in a bound list. Join on the original filenames.
    _collect(con, raw, [[glob.escape(f) for _, f in parts]], parts, names)
    con.unregister("_pb_parts")
    return f"SELECT {', '.join(names) or '1 AS _empty'} FROM _pb_records"


def install(con, files, columns=None):
    """Expose the validated checks for SQL joins in a fresh connection."""
    source = _load(con, files, columns)
    if columns is None:
        # Publish inside this in-memory database so cursor() and duplicate() can also read it.
        con.execute(f"CREATE TABLE posebusters AS {source} ORDER BY _part, _pos")
        con.execute("DROP TABLE _pb_records")
    else:
        con.execute(f"CREATE TEMP VIEW posebusters AS {source}")


def validate(path):
    """Check a current part before treating it as completed work."""
    import duckdb

    with duckdb.connect() as con:
        _load(con, [path], [])


def _arrow(relation):
    fetch = getattr(relation, "to_arrow_table", None) or relation.arrow
    result = fetch()
    return result.read_all() if isinstance(result, pa.RecordBatchReader) else result


def read(files, columns=None):
    """Keep the declared Arrow types and the pandas string/null conventions of the other results tables."""
    import duckdb

    schema = tables.POSEBUSTERS
    selected = schema if columns is None else pa.schema([schema.field(c) for c in columns])
    with duckdb.connect() as con:
        source = _load(con, files, columns)
        data = _arrow(con.sql(f"{source} ORDER BY _part, _pos"))
    return tables._parts_to_frame([data.cast(selected) if len(selected) else data.select([])])


def normalize(rows, schema, owner, path):
    """Validate before publishing and retain the original schema metadata and first occurrence order."""
    import duckdb

    table = tables.to_arrow(rows, schema)
    with duckdb.connect() as con:
        con.register("_candidate", table)
        raw = "SELECT *, ? AS _owner, 0 AS _part, row_number() OVER () - 1 AS _pos FROM _candidate"
        _collect(con, raw, [owner], [(owner, os.fspath(path))], [])
        positions = _arrow(con.sql("SELECT _pos FROM _pb_records ORDER BY _pos")).column(0)
    return table if len(positions) == len(table) else table.take(positions)
