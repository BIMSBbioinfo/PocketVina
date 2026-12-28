"""Lossless identity handling for the files-format CSV export."""
import csv
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

COMBINED_CSV_COLUMNS = ("protein", "molecule_name", "affinity (kcal/mol)", "dist from rmsd l.b.",
                        "dist from rmsd u.b.", "mode", "pocket rank")
_SUFFIX = "_cleaned_out-results"


class OutputCollision(ValueError):
    """A later call could overwrite an earlier result before it is merged."""


@dataclass(frozen=True)
class FilesResultKey:
    """An expected engine output, independent of the contents of its JSON file."""

    receptor: str
    pocket: int
    ligand: str

    @staticmethod
    def ligand_name(filename: str) -> str:
        # Strip only the suffix added by preparation. Prebuilt batches may use plain .pdbqt.
        return filename.removesuffix(".pdbqt").removesuffix("_cleaned")

    @classmethod
    def from_batch(cls, receptor: str, rank: int, filename: str):
        return cls(Path(receptor).stem, rank, cls.ligand_name(filename))

    @classmethod
    def from_legacy(cls, name: str, rank=None):
        """Without a batch index, accept exactly one split compatible with the recorded pocket."""
        if not isinstance(name, str) or not name.endswith(_SUFFIX):
            raise ValueError("unrecognized files result key")
        body = name.removesuffix(_SUFFIX)
        candidates = []
        for match in re.finditer(r"(?=-pocket([1-9][0-9]*)-)", body):
            number = match[1]
            receptor = body[:match.start()]
            ligand = body[match.end(1) + 1:]
            if receptor and ligand and (rank is None or str(rank) == number):
                candidates.append(cls(receptor, int(number), ligand))
        if len(candidates) != 1:
            raise ValueError("ambiguous or inconsistent files result key, need original batch metadata")
        return candidates[0]

    def columns(self, database: bool):
        protein = (self.receptor.removesuffix("_filtered") if database
                   else f"{self.receptor}-pocket{self.pocket}")
        return protein, self.ligand


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate key in files JSON")
    return fields


def load_json(path, expected_name=None):
    with open(path, encoding="utf-8") as file:
        data = json.load(file, object_pairs_hook=_unique_fields)
    if expected_name is not None and (not isinstance(data, dict) or list(data) != [expected_name]):
        raise ValueError(f"unexpected files result key in {path}")
    return data


class _CSVIdentities:
    """One conversion. Track both the raw identity and the identity a CSV consumer sees."""

    def __init__(self, database, expected=None):
        self.database = database
        self.live = expected is not None
        self.keys = {} if expected is None else expected
        self.receptors = {}
        self.modes = set()

    def resolve(self, name, rank, mode) -> FilesResultKey:
        if name not in self.keys:
            if self.live:
                raise ValueError("unexpected files result key")
            self.keys[name] = FilesResultKey.from_legacy(name, rank)
        key = self.keys[name]
        if rank is not None and str(rank) != str(key.pocket):
            raise ValueError("inconsistent pocket rank")
        protein, _ = key.columns(self.database)
        if not protein or self.receptors.setdefault(protein, key.receptor) != key.receptor:
            raise ValueError("protein identity collision in files CSV")
        if mode is not None:
            if not re.fullmatch(r"[1-9][0-9]*", str(mode)):
                raise ValueError("invalid mode number")
            identity = (key, int(mode))
            if identity in self.modes:
                raise ValueError("duplicate files result mode")
            self.modes.add(identity)
        return key


def write_modes(path, entries, database: bool, expected=None):
    """Write all modes without interpreting identifiers as numbers or missing values."""
    if not isinstance(entries, list):
        raise ValueError("expected an array of files results")
    identities = _CSVIdentities(database, expected)
    fields = COMBINED_CSV_COLUMNS[2:]
    required = set(fields)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COMBINED_CSV_COLUMNS)
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("invalid files result entry")
            for name, modes in entry.items():
                if not isinstance(modes, list):
                    raise ValueError("invalid files result modes")
                for mode in modes:
                    if not isinstance(mode, dict) or mode.keys() != required:
                        raise ValueError("invalid files mode columns")
                    rank = mode["pocket rank"]
                    if type(rank) is not int:
                        raise ValueError("invalid pocket rank")
                    if type(mode["mode"]) is not int:
                        raise ValueError("invalid mode number")
                    columns = identities.resolve(name, rank, mode["mode"]).columns(database)
                    writer.writerow((*columns, *(mode[k] for k in fields)))


def convert_legacy(source, destination, database: bool, *, from_csv=False):
    """Replace the requested file only after validating every row. Also works in place."""
    with tempfile.TemporaryDirectory(dir=Path(destination).parent) as tmp:
        staged = Path(tmp) / "results.csv"
        if from_csv:
            with open(source, newline="", encoding="utf-8-sig") as src, staged.open(
                    "w", newline="", encoding="utf-8") as dst:
                reader = csv.DictReader(src, strict=True)
                fields = reader.fieldnames or []
                if ("complex" not in fields or len(fields) != len(set(fields))
                        or {"protein", "molecule_name"} & set(fields)):
                    raise ValueError("invalid legacy complex header")
                extra = [k for k in fields if k != "complex"]
                add_rank = database and "pocket rank" not in fields
                if add_rank:
                    extra.append("pocket rank")
                writer = csv.writer(dst)
                writer.writerow(["protein", "molecule_name", *extra])
                identities = _CSVIdentities(database)
                for row in reader:
                    if None in row or None in row.values():
                        raise ValueError("invalid legacy complex row")
                    key = identities.resolve(row["complex"], row.get("pocket rank"), row.get("mode"))
                    if add_rank:
                        row["pocket rank"] = key.pocket
                    writer.writerow([*key.columns(database), *(row[k] for k in extra)])
        else:
            write_modes(staged, load_json(source), database)
        os.replace(staged, destination)
