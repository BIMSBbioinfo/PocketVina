"""Read a results directory in the "atlas" layout (docs/dev/interfaces.md): tables, poses, structures, exports.

Only committed proteins (those with ``manifest/<protein_id>.json``) are read. Parquet parts of a protein that is
being written, or was left half committed by a crash, are ignored by the DataFrame readers and the DuckDB views.
"""
import contextlib
import csv
import glob
import gzip
import json
import logging
import operator
import os
import re
import stat
import zlib
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .. import pdbqt
from . import pb, posefile, tables
from .pb import PB_KEY
from .sas import decode as decode_sas
from .writer import FORMAT, ResultsDir, _tmp_name, _unlink

logger = logging.getLogger(__name__)

TABLES = ("ligands", "proteins", "pockets", "pocket_runs", "modes", "pairs")
# combined_results.csv of the legacy "files" output
COMBINED_COLUMNS = ("protein", "molecule_name", "affinity (kcal/mol)", "dist from rmsd l.b.", "dist from rmsd u.b.",
                    "mode", "pocket rank")
BEST_COLUMNS = ("protein_id", "ligand_idx", "ligand_id", "vina", "best_pocket", "best_mode", "rmsd_lb", "rmsd_ub",
                "sdf_status", "pb_status")
# best_scores(): the same columns whether PoseBusters ran or not (it runs only sometimes; see posebusters())
BEST_SCORES_COLUMNS = ("protein_id", "ligand_id", "vina", "best_pocket", "best_mode", "ligand_efficiency")
EXPORT_WHAT = ("best", "all")
EXPORT_FORMATS = ("sdf", "pdbqt", "csv")
_CSV_BATCH_SIZE = 32768
_POSE_BATCH_SIZE = 32768
MAX_OPEN_POSE_FILES = 16
# ligand part of export file names: "<protein_id>-pocket<k>-<stem>_best.pdbqt" must stay under NAME_MAX (255 bytes)
MAX_STEM = 100
_STRUCTURE_EXTS = (".pdb.gz", ".cif.gz", ".pdbqt.gz", ".pdb", ".cif", ".pdbqt")
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")
# DuckDB's read_parquet options; without hive_partitioning = false, a key=value folder anywhere in the results path
# ("/scratch/run=1/results") becomes an extra column of every view (pq.read_table: partitioning=None, the same)
_READ_PARQUET = "union_by_name = true, hive_partitioning = false"
# DuckDB 2.0.1 can fold NOT isnan(vina) to true using finite Parquet statistics even when NaNs are present.
# Match pandas notna(), which also admits infinities.
_DOCKED = "best_pocket >= 1 AND (isfinite(vina) OR isinf(vina))"
# PoseBusters results (pocketvina.bust): columns pairs() adds, join keys, schema metadata of a part
PAIRS_DERIVED = ("pb_valid", "ligand_efficiency")
PB_JOIN = ("protein_id", "ligand_idx", "best_pocket", "best_mode")
PB_CHECKS_META = b"pocketvina.pb_checks"
PB_POSES_META = b"pocketvina.poses_sha256"
# columns of the DuckDB pairs view (and of pairs() with PoseBusters results)
PAIRS_VIEW = tables.PAIRS.append(pa.field("pb_valid", pa.bool_())).append(pa.field("ligand_efficiency", pa.float64()))

ProteinArg = Optional[Union[str, Iterable[str]]]


def _text(data: bytes) -> str:
    # surrogateescape: text.encode("utf-8", "surrogateescape") gives the stored bytes back, even if not UTF-8
    return data.decode("utf-8", "surrogateescape")


def short_floats(values) -> np.ndarray:
    """float32 scores as the float64 of their shortest decimal (``-5.2``, not ``-5.199999809``), i.e. the value the
    engine printed, so CSV exports match the legacy ``combined_results.csv`` text."""
    arr = pa.array(np.asarray(values, dtype=np.float32))
    return arr.cast(pa.string()).cast(pa.float64()).to_numpy(zero_copy_only=False)


def _sql_path(path: str) -> str:
    """Quote a literal Parquet path for both DuckDB globbing and the SQL string."""
    return "'" + glob.escape(path).replace("'", "''") + "'"


def _sql_list(strings: Iterable[str]) -> str:
    return "[" + ", ".join(_sql_path(s) for s in strings) + "]"


def _pb_join(files) -> tuple[str, str, str]:
    """Join the validated check set by the four fields of the best pose."""
    if not files:
        return "", "p.pb_status", "CAST(NULL AS BOOLEAN)"
    on = " AND ".join(f"b.{k} = p.{j}" for k, j in zip(PB_KEY, PB_JOIN, strict=True))
    return f" LEFT JOIN posebusters AS b ON {on}", "coalesce(b.pb_status, p.pb_status)", "b.pb_valid"


def _score_limit(top: Optional[int]) -> Optional[int]:
    if top is None:
        return None
    n = operator.index(top)
    if isinstance(top, bool) or n < 0:
        raise ValueError(f"top must be a non-negative int or None, got {top!r}")
    return min(n, 2**63 - 1)  # DuckDB limits are signed 64-bit integers


def _efficiency(vina, heavy: np.ndarray) -> np.ndarray:
    """Use the printed Vina score, with NaN for missing or nonpositive heavy atom counts."""
    return np.divide(-short_floats(vina), heavy, out=np.full(len(heavy), np.nan), where=heavy > 0)


def _csv_target(path):
    """Replace the target of an output symlink, retaining private permissions. Never replace a pipe or device."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        mode = 0o666
    else:
        if not stat.S_ISREG(info.st_mode):
            return path, None  # stream directly
        mode = info.st_mode & 0o777
    return os.path.realpath(path) if os.path.islink(path) else path, mode


@contextlib.contextmanager
def _csv_output(path, columns):
    """Publish a complete CSV only after all batches have been written and the file has closed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    path, mode = _csv_target(path)
    if mode is None:
        with open(path, "w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerow(columns)
            yield stream
        return
    tmp = _tmp_name(path)
    stream = open(tmp, "x", newline="", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, mode))
    try:
        with stream:
            csv.writer(stream, lineterminator="\n").writerow(columns)
            yield stream
        os.replace(tmp, path)
    except BaseException:
        _unlink(tmp)
        raise


def _ordered_batches(query: str, pb_files=None, ligands=None):
    """Stream Arrow batches from a sort or join, limiting the number of concurrent scan buffers."""
    import duckdb

    with duckdb.connect(config={"threads": 1}) as con:
        if pb_files:
            pb.install(con, pb_files, pb.PAIR_COLUMNS, ligands=ligands)
        relation = con.sql(query)
        # DuckDB 1.3.2 exposes fetch_record_batch on connections only.
        read = getattr(relation, "to_arrow_reader", None) or relation.fetch_arrow_reader
        with read(_CSV_BATCH_SIZE) as reader:
            yield from reader


def _mode_batches(path: str):
    """Sort a single batch locally. For larger parts, sort across all batches with stable tie order."""
    columns = ["ligand_idx", "pocket", "mode", "affinity", "rmsd_lb", "rmsd_ub"]
    with pq.ParquetFile(path) as part:
        if not part.metadata.num_rows:
            return
        if part.metadata.num_rows <= _CSV_BATCH_SIZE:
            table = part.read(columns=columns)
            yield from table.sort_by([(c, "ascending") for c in ("pocket", "ligand_idx", "mode")]).to_batches()
            return
    yield from _ordered_batches(f"""
        SELECT {", ".join(columns)}
        FROM read_parquet({_sql_path(path)}, {_READ_PARQUET}, file_row_number = true)
        ORDER BY pocket, ligand_idx, mode, file_row_number""")


def _export_ligands(path: str, *, smiles=False) -> pa.Table:
    """Read export metadata in ligand index order without building a reverse name lookup."""
    columns = ["ligand_idx", "ligand_id"]
    if smiles:
        columns.append("smiles_docked")
    ligands = pq.read_table(path, columns=columns, partitioning=None)
    indices = np.arange(len(ligands), dtype=np.int32)
    if not np.array_equal(ligands["ligand_idx"].to_numpy(), indices):
        ligands = ligands.sort_by([("ligand_idx", "ascending")])
        if not np.array_equal(ligands["ligand_idx"].to_numpy(), indices):
            raise ValueError(f"{path}: expected one ligand per ligand_idx from 0 to {len(ligands) - 1}")
    return ligands.drop(["ligand_idx"])


def _pair_batches(files, pb_files, ligands):
    """Scan pairs in stored order, overlaying current checks only when present."""
    if not pb_files:
        for path in files:
            with pq.ParquetFile(path) as part:
                # The CSV writer consumes one batch at a time. Avoid parallel column buffers.
                yield from part.iter_batches(batch_size=_CSV_BATCH_SIZE, columns=list(BEST_COLUMNS), use_threads=False)
        return

    pb_join, status, _ = _pb_join(pb_files)
    fields = ", ".join(f"p.{name}" for name in BEST_COLUMNS if name != "pb_status")
    # Restore pair order after joining the validated checks.
    query = f"""
        SELECT {fields}, {status} AS pb_status
        FROM read_parquet({_sql_list(files)}, {_READ_PARQUET}, file_row_number = true) AS p
        {pb_join} ORDER BY p.file_row_number"""
    yield from _ordered_batches(query, pb_files, ligands)


def _write_best_batch(batch: pa.RecordBatch, writer) -> None:
    """Keep the legacy decimal and missing-value conventions without building a DataFrame."""
    columns = []
    for name in BEST_COLUMNS:
        values = batch[name].to_numpy(zero_copy_only=False)
        if name in ("vina", "rmsd_lb", "rmsd_ub"):
            values = short_floats(values)
            values = np.where(np.isnan(values), None, values)
        elif name in ("best_pocket", "best_mode"):
            values = np.where(values >= 1, values, None)
        columns.append(values.tolist())
    writer.writerows(zip(*columns, strict=True))


def _file_signature(stat: os.stat_result) -> tuple[int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _version(path: str):
    try:
        return _file_signature(os.stat(path))
    except FileNotFoundError:
        return None


class Results:
    """A results directory written by ``pipeline.run_atlas`` or ``io.importer.import_legacy``.

    ``protein`` arguments are protein ids; ``ligand`` arguments a ligand_id (str) or a ligand_idx (int); ``pocket``
    a P2Rank rank (1-based); ``mode`` 1-based. Unknown proteins, ligands and missing poses raise ``KeyError``.
    Pose files are kept open (at most ``MAX_OPEN_POSE_FILES``); use as a context manager or call ``close()``.
    """

    def __init__(self, path):
        self.path = os.path.abspath(os.path.expanduser(os.fspath(path)))
        self._dir = ResultsDir(self.path)
        self._readers = OrderedDict()
        self._reader_signatures = {}
        self._run_version = None
        self._refresh_run()

    def _run_files(self):
        return _version(self._dir.manifest_file), _version(self._dir.ligands_file)

    def _check_run(self, version):
        if self._run_files() != version:
            raise OSError(f"run changed while reading {self.path}, reopen the results")

    def _snapshot(self, pids, *, checks=False):
        """Track the inputs of a multi-file read. A commit removes its manifest before replacing any parts."""
        paths = [self._dir.manifest_file, self._dir.ligands_file]
        for pid in dict.fromkeys(pids):
            paths.append(self._dir.protein_manifest_file(pid))
            if checks:
                paths.extend(os.path.join(self.path, "tables", name, f"{pid}.parquet")
                             for name in ("pairs", "posebusters"))
        return {path: _version(path) for path in paths}

    @staticmethod
    def _check_snapshot(before, action="reading results, retry the operation"):
        for path, version in before.items():
            if _version(path) != version:
                raise OSError(f"results changed while {action} ({path})")

    def _refresh_run(self):
        """A forced import can change what an integer ligand index means, even after close()."""
        version = self._run_files()
        if version == self._run_version:
            return
        manifest = self._dir.run_manifest()
        if manifest is None:
            raise FileNotFoundError(f"not a PocketVina results directory (no MANIFEST.json): {self.path}")
        if manifest.get("format") != FORMAT:
            raise ValueError(f"{self._dir.manifest_file}: format {manifest.get('format')!r}, expected {FORMAT!r}")
        self._check_run(version)
        if self._readers:
            self.close()
        self._run_version = version
        self._manifest = manifest
        self._ligand_ids = None  # ligand_idx -> ligand_id
        self._ligand_index = None  # ligand_id -> ligand_idx
        self._n_heavy_by_idx = None  # ligand_idx -> heavy atoms of the docked fragment

    def __repr__(self):
        return f"Results({self.path!r})"

    def __fspath__(self):
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Close the open pose files (they are reopened when needed)."""
        while self._readers:
            self._close_reader(next(iter(self._readers)))

    # --- proteins and tables ---------------------------------------------------------------------------------------

    def manifest(self, protein: Optional[str] = None) -> dict:
        """``MANIFEST.json`` of the run, or ``manifest/<protein>.json`` of one protein."""
        if protein is None:
            self._refresh_run()
            return dict(self._manifest)
        return self._dir.protein_manifest(self._protein(protein))

    def proteins(self) -> List[str]:
        """Ids of the committed proteins, sorted."""
        return sorted(self._dir.done_proteins())

    def _protein(self, protein) -> str:
        if not isinstance(protein, str):
            raise TypeError(f"protein must be a protein_id string, not {type(protein).__name__}")
        try:
            done = self._dir.is_done(protein)
        except ValueError:  # not a valid protein_id
            done = False
        if not done:
            raise KeyError(f"protein {protein!r} is not in {self.path} (not docked, or not finished)")
        return protein

    def _protein_ids(self, protein: ProteinArg) -> List[str]:
        if protein is None:
            return self.proteins()
        if isinstance(protein, str):
            return [self._protein(protein)]
        return [self._protein(p) for p in protein]

    def _part_files(self, name: str, protein: ProteinArg = None) -> List[str]:
        if name == "ligands":
            return [self._dir.ligands_file] if os.path.isfile(self._dir.ligands_file) else []
        folder = os.path.join(self.path, "tables", name)
        files = (os.path.join(folder, f"{pid}.parquet") for pid in self._protein_ids(protein))
        return [f for f in files if os.path.isfile(f)]

    def table(self, name: str, protein: ProteinArg = None, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Table ``name`` (one of ``TABLES``, or another folder under ``tables/``) as one DataFrame, for one protein
        id, a list of them or (None) all committed proteins, in protein order."""
        if not isinstance(name, str) or not name or "/" in name or "\\" in name or name.startswith("."):
            raise ValueError(f"invalid table name {name!r}")
        schema = tables.SCHEMAS.get(name)
        if name != "ligands" and schema is None and not os.path.isdir(os.path.join(self.path, "tables", name)):
            raise KeyError(f"no table {name!r} in {self.path}")
        if name == "posebusters":
            return self.posebusters(protein, columns)
        if name == "ligands" and protein is not None:
            raise ValueError("the ligands table is not split by protein")
        columns = list(columns) if columns is not None else None
        files = self._part_files(name, protein)
        if not files:
            return tables._empty_frame(schema if schema is not None else pa.schema([]), columns)
        parts = [pq.read_table(f, columns=columns, partitioning=None) for f in files]
        return tables._parts_to_frame(parts)

    def ligands(self, columns: Optional[List[str]] = None) -> pd.DataFrame:
        return self.table("ligands", columns=columns)

    def pockets(self, protein: ProteinArg = None, columns: Optional[List[str]] = None) -> pd.DataFrame:
        return self.table("pockets", protein, columns)

    def modes(self, protein: ProteinArg = None, columns: Optional[List[str]] = None) -> pd.DataFrame:
        return self.table("modes", protein, columns)

    def pairs(self, protein: ProteinArg = None, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Highest-affinity pose per protein x ligand: the ``pairs`` table, then ``pb_valid`` (only when there are
        PoseBusters results, see ``posebusters``) and ``ligand_efficiency`` (``-vina / n_heavy``, heavy atoms of the
        docked fragment; NaN without a pose). ``pb_status`` / ``pb_valid`` are those of the PoseBusters row of the
        highest-affinity pose (same pocket and mode), if any. ``columns`` may name these derived columns too."""
        cols = list(columns) if columns is not None else None
        checks = cols is None or bool({"pb_status", "pb_valid"} & set(cols))
        protein = self._protein_ids(protein)
        before = self._snapshot(protein, checks=checks)
        if cols is None:
            df = self.table("pairs", protein)
        else:
            read = [c for c in cols if c not in PAIRS_DERIVED]
            if "ligand_efficiency" in cols:
                read += ["ligand_idx", "vina"]
            if {"pb_status", "pb_valid"} & set(cols):
                read += [*PB_JOIN, "pb_status"]
            df = self.table("pairs", protein, list(dict.fromkeys(read)))
        if checks:
            df = self._with_posebusters(df, protein, need_valid=cols is not None and "pb_valid" in cols)
        if cols is None or "ligand_efficiency" in cols:
            df["ligand_efficiency"] = self._ligand_efficiency(df)
        self._check_snapshot(before)
        return df if cols is None else df[cols]

    def best_scores(self, protein: ProteinArg = None, top: Optional[int] = None) -> pd.DataFrame:
        """Lowest Vina score of each protein x ligand, highest-affinity first: one row per docked pair with
        protein_id, ligand_id, vina (kcal/mol), best_pocket, best_mode, ligand_efficiency (-vina / heavy atoms); no
        PoseBusters columns, also when PoseBusters ran (see ``posebusters()``). Ligands without a pose are left out.

        protein: a protein id (the file name without extension), e.g. "1fbl", or a list, e.g. ["1fbl", "2W83"];
        None (default): all proteins.
        top: only the first N rows, e.g. 10; None (default): all rows.
        """
        return self._ranked(protein, _score_limit(top))[0]

    def select(self, protein: str, ligand, pocket=None, mode=1):
        """One protein x ligand pair, to show, check or save (a ``pocketvina.selection.Selection``):
        ``pair = results.select("1fbl", "molecule1")``, then ``pair.show()``, ``pair.bust()``, ``pair.export()``.

        protein: a protein id as in best_scores(), e.g. "1fbl".
        ligand: a ligand id (its name in the SMILES file) as in best_scores(), e.g. "molecule1".
        pocket: a pocket number, e.g. 2; None (default): the pocket of the pair's highest-affinity pose; "all": every
            pocket the ligand was docked into.
        mode: 1 (default): the highest-affinity mode of the pocket; 2, 3, ...: that mode; "all": every mode of the
            pocket(s).
        """
        from ..selection import select

        return select(self, protein, ligand, pocket=pocket, mode=mode)

    def show(self, protein=None, *, path=None, molstar: str = "inline", theme: str = "auto", height: int = 760,
             max_ligands: Optional[int] = 100):
        """The results as on the PocketVina Atlas website's protein page: the 3D view (pocket chips, modes, legend,
        contacts, Save image) beside the tabs Top hits (pick a ligand there), Selected pair, Pockets and Download, with
        a protein menu when there are several proteins. In Jupyter, Colab or VSCode it is shown below the cell;
        elsewhere an HTML file is written (open it in a browser) and its path returned.

        protein: a protein id, e.g. "1fbl", or a list of them; None (default): all proteins.
        path: write the page to this HTML file instead, e.g. "results.html"; returns the path.
        molstar: "inline" (default): the 3D viewer's code is in the page (works offline); "url": loaded from the
            PocketVina Atlas website when the page opens (a much smaller page; needs internet).
        theme: "auto" (default: as the browser), "light" or "dark".
        height: height of the view in a notebook, in pixels, e.g. 900.
        max_ligands: ligands per protein in the page (highest-affinity first), e.g. 50; None: all (a large page for
            a large run).
        """
        from .. import workspace

        return workspace.show(self, protein, path=path, molstar=molstar, theme=theme, height=height,
                              max_ligands=max_ligands)

    def _best_scores_head(self, protein: ProteinArg, n: int) -> Tuple[pd.DataFrame, int]:
        """``(best_scores(protein, top=n), number of rows of best_scores(protein))`` without reading every pair into
        memory (DuckDB: a count and ORDER BY ... LIMIT over the pairs parts), for runs with millions of pairs."""
        return self._ranked(protein, _score_limit(n), count=True)

    def _ranked(self, protein: ProteinArg, top: Optional[int], *, rich=False, count=False):
        """Return the ranked DataFrame and an optional total. Only viz.table needs SMILES and checks."""
        import duckdb

        protein = self._protein_ids(protein)
        before = self._snapshot(protein, checks=rich)
        files = self._part_files("pairs", protein)
        ligands = self._part_files("ligands")
        pb_files = self._posebusters_files(protein) if rich else []
        columns = list(BEST_SCORES_COLUMNS)
        con = duckdb.connect()
        try:
            for name, parts in (("pairs", files), ("ligands", ligands)):
                if parts:
                    con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet({_sql_list(parts)}, "
                                f"{_READ_PARQUET})")
                else:
                    con.register(name, tables.SCHEMAS[name].empty_table())
            # Preserve the input order for equal keys, including repeated protein selections.
            con.execute("CREATE VIEW eligible AS SELECT *, row_number() OVER () AS input_order FROM pairs "
                        f"WHERE {_DOCKED}")
            total = con.execute("SELECT count(*) FROM eligible").fetchone()[0] if count else None
            order = "vina, protein_id, ligand_idx, input_order"
            limit = "" if top is None else f" ORDER BY {order} LIMIT {top}"
            extra = pb_join = ""
            if rich:
                columns.insert(2, "smiles_docked")
                if pb_files:
                    pb.install(con, pb_files, pb.PAIR_COLUMNS, ligands=self._dir.ligands_file)
                pb_join, status, valid = _pb_join(pb_files)
                extra = f", l.smiles_docked, {status} AS pb_status, {valid} AS pb_valid"
            df = con.execute(f"""
                SELECT p.protein_id, p.ligand_id, p.vina, p.best_pocket, p.best_mode, l.n_heavy{extra}
                FROM (SELECT * FROM eligible{limit}) AS p
                LEFT JOIN ligands AS l ON p.ligand_idx = l.ligand_idx{pb_join}
                ORDER BY p.vina, p.protein_id, p.ligand_idx, p.input_order""").df()
            if rich:
                # A check below the cutoff still determines the columns of the original full table.
                show_status, show_valid = df.pb_status.notna().any(), df.pb_valid.notna().any()
                if top is not None and len(df) == top and (not show_status or (pb_files and not show_valid)):
                    show_status, show_valid = con.execute(
                        f"SELECT count({status}) > 0, count({valid}) > 0 FROM eligible p{pb_join}").fetchone()
                if show_status:
                    columns.append("pb_status")
                if show_valid:
                    df["pb_valid"] = df["pb_valid"].astype("boolean")
                    columns.append("pb_valid")
        finally:
            con.close()

        self._check_snapshot(before)
        df = tables._normalize_strings(df)
        heavy = df["n_heavy"].to_numpy(dtype=float, na_value=np.nan)
        df["ligand_efficiency"] = _efficiency(df["vina"], heavy)
        return df[columns], total

    def _n_heavy(self) -> np.ndarray:
        """Heavy atoms of the docked fragment by ligand_idx (float, NaN if unknown or 0)."""
        self._refresh_run()  # both pairs() and the workspace use this cache
        if self._n_heavy_by_idx is None:
            lig = self.ligands(columns=["ligand_idx", "n_heavy"])
            n = np.full(len(lig), np.nan)
            n[lig["ligand_idx"].to_numpy()] = pd.to_numeric(lig["n_heavy"], errors="coerce").to_numpy(dtype=float)
            n[n <= 0] = np.nan
            self._check_run(self._run_version)
            self._n_heavy_by_idx = n
        return self._n_heavy_by_idx

    def _ligand_efficiency(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty:
            return np.zeros(0)
        n_heavy = self._n_heavy()
        idx = df["ligand_idx"].to_numpy().astype(np.int64)
        heavy = np.full(len(idx), np.nan)
        known = (idx >= 0) & (idx < len(n_heavy))
        heavy[known] = n_heavy[idx[known]]
        return _efficiency(df["vina"], heavy)

    def _with_posebusters(self, df: pd.DataFrame, protein: ProteinArg, need_valid: bool) -> pd.DataFrame:
        files = self._posebusters_files(protein)
        if not files:
            if need_valid:
                df["pb_valid"] = pd.array([pd.NA] * len(df), dtype="boolean")
            return df
        checks = pb.read(files, pb.PAIR_COLUMNS, ligands=self._dir.ligands_file)
        checks = checks.rename(columns={"pocket": "best_pocket", "mode": "best_mode", "pb_status": "_pb_status"})
        merged = df.merge(checks, how="left", on=list(PB_JOIN), sort=False, validate="many_to_one")
        merged.index = df.index
        found = merged["_pb_status"].notna()
        df["pb_status"] = merged["_pb_status"].where(found, df["pb_status"])
        df["pb_valid"] = merged["pb_valid"].astype("boolean")
        return df

    # --- PoseBusters -----------------------------------------------------------------------------------------------

    def _posebusters_current(self, path: str, pid: str) -> bool:
        """True if the posebusters part ``path`` was made from the pose file the protein has now (a protein docked
        again keeps its old part until it is checked again)."""
        try:
            meta = pq.read_schema(path).metadata or {}
        except (OSError, pa.ArrowException) as e:
            logger.warning("%s: unreadable PoseBusters table %s: %s", pid, path, e)
            return False
        made_from = meta.get(PB_POSES_META)
        if not made_from:  # not written by pocketvina.bust
            return True
        files = (self._dir.protein_manifest(pid) or {}).get("files", {})
        return made_from.decode() == (files.get(f"poses/{pid}.poses") or {}).get("sha256")

    def _posebusters_files(self, protein: ProteinArg = None) -> List[str]:
        folder = os.path.join(self.path, "tables", "posebusters")
        if not os.path.isdir(folder):
            return []
        out = []
        for pid in self._protein_ids(protein):
            path = os.path.join(folder, f"{pid}.parquet")
            if os.path.isfile(path) and self._posebusters_current(path, pid):
                out.append(path)
        return out

    def posebusters(self, protein: ProteinArg = None, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """PoseBusters results (``tables.POSEBUSTERS``, written by ``pocketvina.bust.bust_results``) of one protein, a
        list or all committed proteins; empty if there are none. Results of a protein docked again since it was
        checked are left out. Bit ``b`` of ``pb_mask`` / ``pb_na_mask`` is check ``posebusters_checks(protein)[b]``."""
        columns = list(columns) if columns is not None else None
        pids = self._protein_ids(protein)
        before = self._snapshot(pids, checks=True)
        files = self._posebusters_files(pids)
        if not files:
            return tables._empty_frame(tables.POSEBUSTERS, columns)
        df = pb.read(files, columns, ligands=self._dir.ligands_file)
        self._check_snapshot(before)
        return df

    def posebusters_checks(self, protein: str) -> List[str]:
        """Names of the PoseBusters checks in the mask bits of a protein's results (``bust.check_names``)."""
        pid = self._protein(protein)
        files = self._posebusters_files(pid)
        if not files:
            raise KeyError(f"{pid}: no PoseBusters results")
        meta = pq.read_schema(files[0]).metadata or {}
        return json.loads(meta.get(PB_CHECKS_META, b"[]"))

    def pocket_runs(self, protein: ProteinArg = None, columns: Optional[List[str]] = None) -> pd.DataFrame:
        return self.table("pocket_runs", protein, columns)

    def duckdb(self):
        """In-memory DuckDB connection to the Parquet files of the committed proteins. With PoseBusters
        checks, ``pairs``, ``ligands`` and ``posebusters`` are snapshots shared by the connection and its cursors. The
        other views read their original file lists on demand. Reconnect after replacing files or adding proteins.

        The ``pairs`` result has the columns of ``pairs()``: the ``pairs`` table with ``pb_status`` / ``pb_valid`` of
        the PoseBusters row of the highest-affinity pose (same pocket and mode; ``pb_valid`` is NULL without one,
        also when there are no PoseBusters results) and ``ligand_efficiency`` (``-vina / n_heavy``, NULL if
        ``n_heavy`` is unknown).
        """
        import duckdb

        pids = self.proteins()
        con = duckdb.connect()
        try:
            before = self._snapshot(pids, checks=True)
            pb_files = self._posebusters_files(pids)
            if pb_files:
                # Each scan worker can buffer a full row group of ligand structures. Bound the
                # build on many-core hosts, then restore the connection's query parallelism.
                threads = con.execute("SELECT current_setting('threads')").fetchall()[0][0]
                if threads > 4:
                    con.execute("SET threads = 4")
                # Release validation scratch space before loading the wide ligand table.
                pb.install(con, pb_files, ligands=self._dir.ligands_file)
            for name in TABLES:
                if name == "pairs":
                    continue  # below: it joins the ligands and the PoseBusters results
                files = self._part_files(name, pids)
                if not files:
                    con.from_arrow(tables.SCHEMAS[name].empty_table()).create(name)
                    continue
                # an explicit file list, not a glob: a view is re-read at every query, and a glob would then also match
                # the parts of a protein that another process is committing (no manifest yet)
                kind = "TABLE" if pb_files and name == "ligands" else "VIEW"
                con.execute(f"CREATE {kind} {name} AS SELECT * FROM read_parquet({_sql_list(files)}, {_READ_PARQUET})")
            self._install_pairs(con, pids, pb_files)
            if pb_files and threads > 4:
                con.execute(f"SET threads = {threads}")
            self._check_snapshot(before, "opening DuckDB, reconnect")
        except BaseException:
            con.close()
            raise
        return con

    def _install_pairs(self, con, pids, pb_files):
        """Keep unchecked queries lazy. Freeze scores and checks together when checks exist."""
        files = self._part_files("pairs", pids)
        if not files:
            con.from_arrow(PAIRS_VIEW.empty_table()).create("pairs")
            return
        pb_join, pb_status, pb_valid = _pb_join(pb_files)
        kind = "TABLE" if pb_files else "VIEW"
        # the score as the engine printed it (short_floats: -6.3, not -6.300000190734863)
        con.execute(f"""
            CREATE {kind} pairs AS
            SELECT p.* REPLACE ({pb_status} AS pb_status), {pb_valid} AS pb_valid,
                   CASE WHEN l.n_heavy > 0 THEN -CAST(CAST(p.vina AS VARCHAR) AS DOUBLE) / l.n_heavy END
                       AS ligand_efficiency
            FROM read_parquet({_sql_list(files)}, {_READ_PARQUET}) AS p
            LEFT JOIN (SELECT ligand_idx, n_heavy FROM ligands) AS l ON l.ligand_idx = p.ligand_idx{pb_join}""")

    # --- ligands ---------------------------------------------------------------------------------------------------

    def _ligand_row(self, name, protein, i, columns):
        """First matching metadata row for a single view, without materializing a full DataFrame."""
        for path in self._part_files(name, protein):
            rows = pq.read_table(path, columns=columns, filters=[("ligand_idx", "=", i)], partitioning=None)
            if len(rows):
                return rows.slice(0, 1).to_pylist()[0]
        return None

    def _load_ligand_index(self):
        self._refresh_run()
        if self._ligand_ids is None:
            df = self.ligands(columns=["ligand_idx", "ligand_id"])
            ids = np.empty(len(df), dtype=object)
            ids[df["ligand_idx"].to_numpy()] = df["ligand_id"].to_numpy()
            self._check_run(self._run_version)
            self._ligand_ids = ids
            self._ligand_index = {lig: i for i, lig in enumerate(ids)}
        return self._ligand_ids

    def ligand_idx(self, ligand) -> int:
        """``ligand_idx`` of a ligand_id (str) or a ligand_idx (int, checked)."""
        ids = self._load_ligand_index()
        if isinstance(ligand, str):
            try:
                return self._ligand_index[ligand]
            except KeyError:
                raise KeyError(f"no ligand {ligand!r} in {self.path}") from None
        if isinstance(ligand, (bool, np.bool_)):
            raise TypeError("ligand must be a ligand_id (str) or a ligand_idx (int), not bool")
        try:
            i = operator.index(ligand)
        except TypeError:
            raise TypeError(f"ligand must be a ligand_id (str) or a ligand_idx (int), not {type(ligand).__name__}") \
                from None
        if not 0 <= i < len(ids):
            raise KeyError(f"ligand_idx {i} out of range 0..{len(ids) - 1}")
        return i

    def ligand_id(self, ligand) -> str:
        index = self.ligand_idx(ligand)
        return self._ligand_ids[index]

    # --- poses and structures --------------------------------------------------------------------------------------

    def _close_reader(self, pid: str) -> None:
        del self._reader_signatures[pid]
        self._readers.pop(pid).close()

    def _reader(self, pid: str) -> posefile.Reader:
        path = os.path.join(self.path, "poses", f"{pid}.poses")
        if pid in self._readers:
            try:
                current = _file_signature(os.stat(path))
            except OSError:
                self._close_reader(pid)
                raise
            if current == self._reader_signatures[pid]:
                self._readers.move_to_end(pid)
                return self._readers[pid]
            self._close_reader(pid)

        # A commit can replace the path while Reader loads the index. Check the actual open file.
        for _ in range(3):
            reader = posefile.Reader(path)
            try:
                signature = _file_signature(os.fstat(reader.f.fileno()))
                if signature == _file_signature(os.stat(path)):
                    break
            except BaseException:
                reader.close()
                raise
            reader.close()
        else:
            raise OSError(f"pose file changed repeatedly while opening: {path}")

        while len(self._readers) >= MAX_OPEN_POSE_FILES:
            self._close_reader(next(iter(self._readers)))
        self._readers[pid] = reader
        self._reader_signatures[pid] = signature
        return reader

    def _pose_reader(self, protein, ligand):
        # A forced reimport can refresh the ligand index while the old pose file is still on disk.
        # Compare with the run from before the lookup, even if ligand_idx refreshed this Results.
        version = self._run_files()
        pid, i = self._protein(protein), self.ligand_idx(ligand)
        reader = self._reader(pid)
        self._check_run(version)
        if not self._dir.is_done(pid):
            raise OSError(f"results changed while opening poses for {pid}, retry the operation")
        return pid, i, reader

    def _block(self, protein, ligand, pocket) -> bytes:
        pid, i, reader = self._pose_reader(protein, ligand)
        k = operator.index(pocket)
        if not 1 <= k <= reader.K or i >= reader.N:
            raise KeyError(f"{pid}: no pocket {k} for ligand_idx {i} (pockets 1..{reader.K}, {reader.N} ligands)")
        data = reader.modes(i, k)
        if data is None:
            raise KeyError(f"{pid}: no engine output for ligand {ligand!r} in pocket {k}")
        return data

    def pose_block(self, protein: str, ligand, pocket: int) -> str:
        """The engine output (all MODELs) of a ligand in a pocket, byte for byte as the engine wrote it."""
        return _text(self._block(protein, ligand, pocket))

    def pose_model(self, protein: str, ligand, pocket: int, mode: int) -> str:
        """One MODEL (``MODEL ... ENDMDL``) of the engine output; ``IndexError`` if there is no such mode."""
        return _text(pdbqt.model(self._block(protein, ligand, pocket), operator.index(mode)))

    def top_sdf(self, protein: str, ligand) -> Optional[str]:
        """SDF of the ligand's highest-affinity pose in the protein (section A), or None if there is none."""
        _, i, reader = self._pose_reader(protein, ligand)
        if i >= reader.N:
            return None
        data = reader.top(i)
        return None if data is None else _text(data)

    def structure_path(self, protein: str) -> str:
        """Path of the stored input structure (``structures/<protein_id>.pdb.gz``, ``.pdbqt.gz``, ...)."""
        pid = self._protein(protein)
        files = (self._dir.protein_manifest(pid) or {}).get("files", {})
        listed = sorted(rel for rel in files if rel.startswith("structures/"))
        candidates = [os.path.join(self.path, *rel.split("/")) for rel in listed]
        candidates += [os.path.join(self.path, "structures", pid + ext) for ext in _STRUCTURE_EXTS]
        for path in candidates:
            if os.path.isfile(path):
                return path
        raise FileNotFoundError(f"{pid}: no structure file in {os.path.join(self.path, 'structures')}")

    def structure(self, protein: str) -> bytes:
        """The input structure (PDB, mmCIF or PDBQT text), decompressed."""
        path = self.structure_path(protein)
        with open(path, "rb") as f:
            data = f.read()
        return gzip.decompress(data) if path.endswith(".gz") else data

    def sas(self, protein: str) -> Optional[dict]:
        """P2Rank's solvent accessible surface (SAS) points of a protein, or None if the results have none (its pockets
        came from a CSV file, or the results were written by an older PocketVina):

            res.sas("1fbl")["pockets"]["1"][:2]   # [[x, y, z, score], [x, y, z, score]]

        A dict with "protein", "pockets" (the points of each docked pocket, by P2Rank rank), "other_pockets" (the
        points of P2Rank's other pockets) and "rest" (the points in no pocket); a point is [x, y, z, score]. Read from
        ``sas/<protein_id>.json.gz`` (see the Results format page of the documentation).

        protein: a protein id, e.g. "1fbl".
        """
        pid = self._protein(protein)
        rel = f"sas/{pid}.json.gz"
        if rel not in (self._dir.protein_manifest(pid) or {}).get("files", {}):
            return None  # none, or one left by an earlier run of the protein
        path = os.path.join(self.path, *rel.split("/"))
        try:
            with open(path, "rb") as f:
                return decode_sas(f.read())
        except (OSError, ValueError, EOFError, zlib.error) as e:
            logger.warning("%s: cannot read the SAS points %s: %s", pid, path, e)
            return None

    # --- exports ---------------------------------------------------------------------------------------------------

    def to_combined_csv(self, path, protein: ProteinArg = None) -> str:
        """Write every mode as a row of the legacy ``combined_results.csv`` (``COMBINED_COLUMNS``; ``protein`` is
        ``<protein_id>-pocket<k>``, ``molecule_name`` the ligand_id); returns the path. Rows are in protein, pocket,
        ligand_idx, mode order; scores are written as the engine printed them."""
        pids = self._protein_ids(protein)
        path = os.path.abspath(os.path.expanduser(os.fspath(path)))
        before = self._snapshot(pids)
        with _csv_output(path, COMBINED_COLUMNS) as f:
            ids = None
            for pid in pids:
                files = self._part_files("modes", pid)
                if not files:
                    continue
                part, = files
                for m in _mode_batches(part):
                    if ids is None:
                        ids = _export_ligands(self._dir.ligands_file)["ligand_id"].combine_chunks()
                    pocket = m["pocket"].to_numpy()
                    df = pd.DataFrame({
                        "protein": [f"{pid}-pocket{k}" for k in pocket],
                        "molecule_name": ids.take(m["ligand_idx"]).to_numpy(zero_copy_only=False),
                        "affinity (kcal/mol)": short_floats(m["affinity"]),
                        "dist from rmsd l.b.": short_floats(m["rmsd_lb"]),
                        "dist from rmsd u.b.": short_floats(m["rmsd_ub"]),
                        "mode": m["mode"].to_numpy(),
                        "pocket rank": pocket,
                    })
                    df.to_csv(f, header=False, index=False, lineterminator="\n")
            self._check_snapshot(before)
        return path

    def _best_csv(self, path, pids) -> str:
        before = self._snapshot(pids, checks=True)
        with _csv_output(path, BEST_COLUMNS) as f:
            writer = csv.writer(f, lineterminator="\n")
            for pid in pids:
                files = self._part_files("pairs", pid)
                if not files:
                    continue
                for batch in _pair_batches(files, self._posebusters_files(pid), self._dir.ligands_file):
                    _write_best_batch(batch, writer)
            self._check_snapshot(before)
        return path

    @staticmethod
    def _file_stems(ids) -> np.ndarray:
        """A file-name-safe, case-insensitively unique stem of at most ``MAX_STEM`` characters (+ a ``_<i>`` suffix
        when needed) per ligand_idx."""
        stems, seen = np.empty(len(ids), dtype=object), set()
        for i, lig in enumerate(ids):
            stem = _UNSAFE_CHARS.sub("_", str(lig))[:MAX_STEM]
            if not stem.strip("."):
                stem = f"ligand{i}"
            if stem.lower() in seen:
                base, n = f"{stem}_{i}", 1
                stem = base
                while stem.lower() in seen:  # "<stem>_<i>" may be another ligand's id
                    n += 1
                    stem = f"{base}_{n}"
            seen.add(stem.lower())
            stems[i] = stem
        return stems

    def export(self, out_dir, what: str = "best", fmt: str = "sdf", protein: ProteinArg = None) -> List[str]:
        """Write poses or tables as plain files under ``out_dir``; returns the paths written.

        SDF and PDBQT exports read ligand metadata once per call and process protein tables in batches.
        Ligand file names and the list of written paths still grow with the size of the export.

        - ``fmt="sdf"``: ``what="best"`` the stored highest-affinity pose per protein x ligand
          (``<protein_id>/<protein_id>-pocket<k>-<ligand>_best.sdf``); ``what="all"`` every mode of every engine
          output converted with ``pocketvina.convert`` (needs the docked SMILES;
          ``<protein_id>/<protein_id>-pocket<k>-<ligand>_out.sdf``, modes that do not convert are left out).
        - ``fmt="pdbqt"``: the MODEL of the highest-affinity pose (``..._best.pdbqt``), or every engine output as
          written (``..._out.pdbqt``).
        - ``fmt="csv"``: ``best_poses.csv`` (the pairs table), or ``combined_results.csv`` (``to_combined_csv``).
        """
        if what not in EXPORT_WHAT:
            raise ValueError(f"what must be one of {EXPORT_WHAT}, got {what!r}")
        if fmt not in EXPORT_FORMATS:
            raise ValueError(f"fmt must be one of {EXPORT_FORMATS}, got {fmt!r}")
        out = os.path.abspath(os.path.expanduser(os.fspath(out_dir)))
        pids = self._protein_ids(protein)
        if fmt == "csv":
            if what == "all":
                return [self.to_combined_csv(os.path.join(out, "combined_results.csv"), pids)]
            return [self._best_csv(os.path.join(out, "best_poses.csv"), pids)]
        os.makedirs(out, exist_ok=True)
        if not pids:
            return []
        version = self._run_files()
        ligands = _export_ligands(self._dir.ligands_file, smiles=what == "all" and fmt == "sdf")
        stems = self._file_stems(ligands["ligand_id"].to_numpy())
        written: List[str] = []
        failed: Dict[str, int] = {}
        for pid in pids:
            before = self._snapshot([pid])
            self._check_run(version)
            if what == "best":
                self._export_best(out, pid, fmt, stems, written, before)
            elif fmt == "pdbqt":
                self._export_blocks(out, pid, stems, written, before)
            else:
                self._export_all_sdf(out, pid, stems, written, failed, ligands, before)
        if failed:
            logger.warning("export: %d pose(s) not converted to SDF (%s)", sum(failed.values()),
                           ", ".join(f"{k}: {v}" for k, v in sorted(failed.items())))
        logger.info("export: %d file(s) written to %s", len(written), out)
        return written

    @staticmethod
    def _write(path: str, data: bytes, written: List[str]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        written.append(path)

    def _pose_rows(self, name, pid, columns, before):
        """Yield projected rows in file order, including across Parquet row groups."""
        for path in self._part_files(name, pid):
            with pq.ParquetFile(path) as part:
                # Both the pose reader and this Parquet file are now open. A later atomic
                # replacement cannot redirect either descriptor to a different commit.
                self._check_snapshot(before)
                for batch in part.iter_batches(batch_size=_POSE_BATCH_SIZE, columns=columns):
                    yield from zip(*(batch[c].to_pylist() for c in columns), strict=True)

    def _export_best(self, out, pid, fmt, stems, written, before):
        columns = ["ligand_idx", "best_pocket", "top_length" if fmt == "sdf" else "best_mode"]
        reader = self._reader(pid)
        for i, k, value in self._pose_rows("pairs", pid, columns, before):
            if k < 1 or (fmt == "sdf" and not value):
                continue
            path = os.path.join(out, pid, f"{pid}-pocket{k}-{stems[i]}_best.{fmt}")
            if fmt == "sdf":
                self._write(path, reader.top(i), written)
            else:
                self._write(path, pdbqt.model(reader.modes(i, k), value), written)

    def _export_blocks(self, out, pid, stems, written, before):
        reader = self._reader(pid)
        for i, k, length in self._pose_rows("pocket_runs", pid, ["ligand_idx", "pocket", "length"], before):
            if length:
                self._write(os.path.join(out, pid, f"{pid}-pocket{k}-{stems[i]}_out.pdbqt"),
                            reader.modes(i, k), written)

    def _export_all_sdf(self, out, pid, stems, written, failed, ligands, before):
        from .. import convert

        ids, smiles = ligands["ligand_id"], ligands["smiles_docked"]
        columns = ["ligand_idx", "pocket", "status", "length"]
        reader = self._reader(pid)
        for i, k, status, length in self._pose_rows("pocket_runs", pid, columns, before):
            if status != "ok" or not length:
                continue
            smi, lid = smiles[i].as_py(), ids[i].as_py()
            block = reader.modes(i, k)
            records = []
            for m in pdbqt.parse_modes(block):
                if not isinstance(smi, str) or not smi:
                    failed["no SMILES"] = failed.get("no SMILES", 0) + 1
                    continue
                # the fields of the best-pose SDFs (pipeline.run_atlas, importer)
                props = {"_Name": lid, "protein_id": pid, "ligand_idx": i, "pocket": k, "mode": m.mode,
                         "affinity": m.affinity}
                sdf, sdf_status = convert.pose_to_sdf(block[m.raw_offset:m.raw_offset + m.raw_length], smi, props)
                if sdf:
                    records.append(sdf)
                else:
                    failed[sdf_status] = failed.get(sdf_status, 0) + 1
            if records:
                self._write(os.path.join(out, pid, f"{pid}-pocket{k}-{stems[i]}_out.sdf"), b"".join(records),
                            written)
