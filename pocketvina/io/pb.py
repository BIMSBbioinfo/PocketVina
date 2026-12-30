"""One current PoseBusters record per pose, shared by readers and the atomic writer."""
import glob
import os
from collections.abc import Mapping

import pyarrow as pa

from . import tables

PB_KEY = ("protein_id", "ligand_idx", "pocket", "mode")
PAIR_COLUMNS = [*PB_KEY, "pb_status", "pb_valid"]
_KEYS = ", ".join(PB_KEY)
_TYPES = {pa.string(): "VARCHAR", pa.int8(): "TINYINT", pa.int16(): "SMALLINT", pa.int32(): "INTEGER",
          pa.bool_(): "BOOLEAN", pa.float32(): "FLOAT"}


class PoseBustersIntegrityError(ValueError):
    """Stored checks disagree for a pose or belong to a different protein or ligand."""

    def __init__(self, category, protein, path, key):
        self.category, self.protein, self.path, self.key = category, protein, path, tuple(key)
        super().__init__(f"PoseBusters integrity [{category}] for protein {protein!r} in {path!r}, key {self.key!r}. "
                         "Recompute with pocketvina bust --results RESULTS --protein PROTEIN --overwrite "
                         "using the intended configuration and pose selection.")


def _collect(con, raw, params, parts, columns, ligands=None):
    """Group complete typed rows before projection. Keep the validated snapshot local to this connection."""
    # DuckDB rounds fractional integers on CAST. Check the original values before grouping
    # so a malformed key or mask cannot silently collapse into a valid record.
    fields, invalid = [], []
    for field in tables.POSEBUSTERS:
        raw_field = f"src.{field.name}"
        cast = f"TRY_CAST({raw_field} AS {_TYPES[field.type]})"
        fields.append(f"{cast} AS {field.name}")
        if not field.nullable:
            invalid.append(f"{cast} IS NULL")
        elif not pa.types.is_string(field.type):
            invalid.append(f"({raw_field} IS NOT NULL AND {cast} IS NULL)")
        if pa.types.is_integer(field.type):
            # Comparing VARCHAR and INTEGER directly can round the string a second time.
            invalid.append(f"TRY_CAST({raw_field} AS DOUBLE) IS DISTINCT FROM {cast}")
        elif pa.types.is_boolean(field.type):
            # DuckDB casts every nonzero number to true, which can hide a malformed duplicate.
            invalid.append(f"coalesce(TRY_CAST({raw_field} AS DOUBLE) NOT IN (0, 1), false)")
    projection = ", ".join(dict.fromkeys((*PB_KEY, "ligand_id", *columns)))
    # Grouping compares NULLs equally and distinguishes a stored NaN from NULL. Ordinals restore input order
    # only after equality has been established. A replacement cannot change the data between check and use.
    con.execute(f"""
        CREATE TEMP TABLE _pb_records AS
        SELECT {projection}, _owner, _invalid, first_row.part AS _part, first_row.pos AS _pos FROM (
            SELECT {", ".join(fields)}, _owner, bool_or({" OR ".join(invalid)}) AS _invalid,
                   min(struct_pack(part := _part, pos := _pos)) AS first_row
            FROM ({raw}) src GROUP BY ALL
        )""", params)
    issue = con.execute(f"""
        SELECT min(_part) AS part_id, {_KEYS}, protein_id IS DISTINCT FROM _owner AS misplaced,
               bool_or(_invalid) AS malformed
        FROM _pb_records GROUP BY {_KEYS}, _owner
        HAVING malformed OR misplaced OR count(*) > 1
        ORDER BY misplaced DESC, part_id, {_KEYS} LIMIT 1""").fetchone()
    if issue:
        part, *key, misplaced, malformed = issue
        owner, path = parts[part]
        category = "invalid-record" if malformed else "wrong-owner" if misplaced else "conflicting-records"
        raise PoseBustersIntegrityError(category, owner, path, key)

    if ligands is not None:
        # A forced reimport can reuse an index for another ligand. Older checks can lack a pose digest.
        wrong = con.execute(f"""
            SELECT _part, {_KEYS} FROM _pb_records
            ANTI JOIN read_parquet(?, hive_partitioning=false) USING (ligand_idx, ligand_id)
            ORDER BY _part, _pos LIMIT 1""", [glob.escape(os.fspath(ligands))]).fetchone()
        if wrong:
            part, *key = wrong
            owner, path = parts[part]
            raise PoseBustersIntegrityError("wrong-ligand", owner, path, key)


def _load(con, files, columns, ligands):
    """Read each part once. Keep only the keys and requested fields after checking complete records."""
    import duckdb

    parts = [(os.path.splitext(os.path.basename(f))[0], f) for f in dict.fromkeys(map(os.fspath, files))]
    names = tables.POSEBUSTERS.names if columns is None else [tables.POSEBUSTERS.field(c).name for c in columns]
    con.register("_pb_parts", pa.table({"_part": range(len(parts)), "_owner": [p for p, _ in parts],
                                        "_path": [f for _, f in parts]}))
    fields = ", ".join(f"r.{field.name}" for field in tables.POSEBUSTERS)
    raw = f"""SELECT {fields}, p._owner, p._part, r.file_row_number AS _pos
             FROM read_parquet(?, filename=true, file_row_number=true, union_by_name=true, hive_partitioning=false) r
             JOIN _pb_parts p ON r.filename = p._path"""
    # DuckDB expands globs even in a bound list. Join on the original filenames.
    try:
        _collect(con, raw, [[glob.escape(f) for _, f in parts]], parts, names, ligands)
    except (duckdb.BinderException, PoseBustersIntegrityError) as error:
        # A missing column causes a binding error if absent everywhere. Otherwise union_by_name
        # fills it with NULL. Inspect individual schemas only on these error paths.
        import pyarrow.parquet as pq

        candidates = parts
        if isinstance(error, PoseBustersIntegrityError):
            if error.category != "invalid-record":
                raise
            candidates = [(error.protein, error.path)]
        for owner, path in candidates:
            present = set(pq.read_schema(path).names)
            missing = [f.name for f in tables.POSEBUSTERS if not f.nullable and f.name not in present]
            if missing:
                raise PoseBustersIntegrityError("missing-columns", owner, path, missing) from None
        raise
    con.unregister("_pb_parts")
    return f"SELECT {', '.join(names) or '1 AS _empty'} FROM _pb_records"


def install(con, files, columns=None, *, ligands):
    """Expose the validated checks for SQL joins in a fresh connection."""
    source = _load(con, files, columns, ligands)
    if columns is None:
        # Publish inside this in-memory database so cursor() and duplicate() can also read it.
        con.execute(f"CREATE TABLE posebusters AS {source} ORDER BY _part, _pos")
        con.execute("DROP TABLE _pb_records")
    else:
        con.execute(f"CREATE TEMP VIEW posebusters AS {source}")


def validate(path, *, ligands):
    """Check a current part before treating it as completed work."""
    import duckdb

    with duckdb.connect() as con:
        _load(con, [path], [], ligands)


def _arrow(relation):
    fetch = getattr(relation, "to_arrow_table", None) or relation.arrow
    result = fetch()
    return result.read_all() if isinstance(result, pa.RecordBatchReader) else result


def read(files, columns=None, *, ligands=None):
    """Keep the declared Arrow types and the pandas string/null conventions of the other results tables."""
    import duckdb

    schema = tables.POSEBUSTERS
    selected = schema if columns is None else pa.schema([schema.field(c) for c in columns])
    with duckdb.connect() as con:
        source = _load(con, files, columns, ligands)
        data = _arrow(con.sql(f"{source} ORDER BY _part, _pos"))
    return tables._parts_to_frame([data.cast(selected) if len(selected) else data.select([])])


def normalize(rows, schema, owner, path, *, ligands=None):
    """Validate before publishing and retain the original schema metadata and first occurrence order."""
    import duckdb

    table = tables.to_arrow(rows, schema)
    # Arrow also treats every nonzero number as true. Validate the original array before
    # duplicate detection, while keeping the declared schema for the returned table.
    candidate = table
    values = None
    if isinstance(rows, pa.Table) and "pb_valid" in rows.column_names:
        values = rows["pb_valid"]
    elif isinstance(rows, Mapping):
        values = rows.get("pb_valid")
    if isinstance(values, (pa.Array, pa.ChunkedArray)) and not pa.types.is_boolean(values.type):
        candidate = table.set_column(schema.get_field_index("pb_valid"), "pb_valid", values)
    with duckdb.connect() as con:
        con.register("_candidate", candidate)
        raw = "SELECT *, ? AS _owner, 0 AS _part, row_number() OVER () - 1 AS _pos FROM _candidate"
        _collect(con, raw, [owner], [(owner, os.fspath(path))], [], ligands)
        positions = _arrow(con.sql("SELECT _pos FROM _pb_records ORDER BY _pos")).column(0)
    return table if len(positions) == len(table) else table.take(positions)
