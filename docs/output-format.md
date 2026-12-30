# Results format

A run with `output_format="atlas"` writes one results folder. This is the default of `pocketvina dock`. The folder
has Parquet tables with the scores and one compressed pose file per protein, as in the PocketVina Atlas.

## Results directory

A run writes this folder:

```text
results/
  MANIFEST.json                      the run: PocketVina version, settings, checksum of the ligand list
  manifest/<protein_id>.json         written last for each protein: the protein is done
  poses/<protein_id>.poses           highest-affinity pose per ligand as SDF, every engine output as PDBQT
  structures/<protein_id>.pdb.gz     the input structure, gzipped
  sas/<protein_id>.json.gz           P2Rank's solvent accessible surface points, when the run ran P2Rank
  tables/
    ligands.parquet                  one table for the whole run
    proteins/<protein_id>.parquet    the other tables have one part per protein
    pockets/<protein_id>.parquet
    pocket_runs/<protein_id>.parquet
    modes/<protein_id>.parquet
    pairs/<protein_id>.parquet
    posebusters/<protein_id>.parquet  after PoseBusters checks
```

To resume an interrupted run, use the same inputs and output folder. PocketVina skips any protein with a
`manifest/<protein_id>.json` file. It does not check whether the structure or pocket file has changed under the
same name. You can change the GPUs, temporary folder and timeouts when resuming.

Use a **new output folder** when changing inputs, docking settings or engine versions. For example, starting
in a fresh folder after upgrading from 0.4.9 to 0.5.0 keeps results from the two engines separate.

PocketVina normally refuses changes to the ligand list or settings such as the seed, box size or P2Rank model.
`--force` replaces the run definition in `MANIFEST.json`. If the ligand IDs and input SMILES are unchanged and
in the same order, completed proteins stay in place even when the settings change.

## Reading results

### pandas

`Results` returns pandas DataFrames. Text columns in result tables have
`object` dtype. Missing text is `None` and an empty string stays `""`.

Open a results folder:

```python
from pocketvina.io.results import Results

res = Results("results")
```

The protein ids, sorted:

```python
res.proteins()
```

The highest-affinity pose of each protein and ligand:

```python
pairs = res.pairs()
```

The 10 of them with the lowest Vina score:

```python
pairs.sort_values("vina").head(10)
```

The P2Rank pockets of one protein, with their score, probability and centre:

```python
res.pockets("1fbl")[["pocket", "score", "probability", "center_x", "center_y", "center_z"]]
```

Every pose of one protein with its Vina score (`affinity`). `columns` reads only these columns:

```python
res.modes("1fbl", columns=["ligand_idx", "pocket", "mode", "affinity"])
```

The ligands, with the SMILES docked and whether their preparation worked (`status`):

```python
res.ligands(columns=["ligand_idx", "ligand_id", "smiles_docked", "status"])
```

The SDF text of the highest-affinity pose of a protein and ligand:

```python
res.top_sdf("1fbl", "molecule1")
```

The input structure of a protein, as bytes:

```python
res.structure("1fbl")
```

P2Rank's solvent accessible surface (SAS) points of a protein ([SAS points](#sas-points)), or None:

```python
res.sas("1fbl")
```

`Results` reads only the proteins that are done.

A saved selection keeps its poses in memory. If the run or selected protein has been replaced,
call `select()` again before showing it, checking it or exporting its protein. Exporting just the
saved poses still works. If a reader reports that results changed during a read or export, retry
after the writer finishes. A failed CSV export preserves the previous regular file. A symlink
continues to point to its target. Pipes and devices receive the stream directly. A multi-file
SDF or PDBQT export can leave files already written.

### DuckDB

`Results.duckdb()` opens a DuckDB connection to the committed results.

```python
con = res.duckdb()
```

When current PoseBusters checks exist, the connection and its cursors share a snapshot of
`pairs`, `ligands` and `posebusters`. This uses extra memory, including the stored ligand structures.
Other tables are read from their original file lists on demand. Reconnect after adding or replacing
proteins or updating checks, especially before joining a snapshot with other tables.

`.df()` gives the rows as a pandas DataFrame, here the 10 protein x ligand pairs with the
lowest Vina score:

```python
con.sql("""
    SELECT p.protein_id, p.ligand_id, p.vina, round(p.ligand_efficiency, 3) AS le, l.smiles_docked
    FROM pairs p JOIN ligands l USING (ligand_idx)
    ORDER BY p.vina LIMIT 10
""").df()
```

You can run SQL from the command line too, here the lowest Vina score of each ligand over all proteins, lowest first:

```bash
pocketvina query --results results "SELECT ligand_id, min(vina) AS best FROM pairs GROUP BY ligand_id ORDER BY best"
```

With `--csv`, the rows are saved as a CSV file, here every pose with a Vina score below -9:

```bash
pocketvina query --results results --csv strong.csv "SELECT * FROM modes WHERE affinity < -9"
```

## Exports

`pocketvina export` writes poses and tables as plain files. With `--what best --format sdf`, it writes the
highest-affinity pose of each protein and ligand, one SDF file per protein x ligand:

```bash
pocketvina export --results results --what best --format sdf --out best_poses
```

With `--what all --format pdbqt`, it writes every engine output:

```bash
pocketvina export --results results --what all --format pdbqt --out outputs
```

With `--what best --format csv`, it writes the highest-affinity pose of each protein and ligand as a table,
`best_poses.csv`:

```bash
pocketvina export --results results --what best --format csv --out tables
```

With `--what all --format csv`, it writes `combined_results.csv`, as in v0.1:

```bash
pocketvina export --results results --what all --format csv --out tables
```

In Python, use `res.export(out_dir, what=..., fmt=...)` and `res.to_combined_csv(path)`.
Both CSV exports write batches to a temporary file in the destination folder. If an
export fails, the previous CSV stays in place. Allow enough space for the new file
alongside the previous one.

## Tables

All tables are Parquet files. "null" marks columns that can be empty. Vina scores are in kcal/mol, distances in Å.

### Ids

- `protein_id`: the structure file name without extension. Characters other than `A-Za-z0-9._-` become `_`.
- `ligand_id`: the `molecule_name` of the input. `ligand_idx` is its row in `tables/ligands.parquet`, from 0.
- `pocket`: the P2Rank rank of the pocket, where 1 is the best.
- `mode`: the rank of a pose within one pocket, where 1 is the highest-affinity pose.

The highest-affinity pose of a ligand has the lowest Vina score over all docked pockets. Ties go to the lower pocket,
then the lower mode.

### ligands

The prepared ligands.

| Column | Type | Meaning |
| --- | --- | --- |
| `ligand_idx`, `ligand_id` | int32, string | |
| `smiles_input` | string | the SMILES as given |
| `smiles_docked` | string, null | the SMILES docked: the largest fragment of a salt or mixture |
| `inchikey`, `n_heavy` | string null, int16 null | InChIKey and heavy atoms of the docked molecule |
| `prep_method`, `seed` | string, int64 null | `standard` or `legacy`, and the seed of the 3D structure |
| `status`, `error` | string, string null | `ok`, or why preparation failed, such as `invalid_smiles` or `unsupported_element` |
| `pdbqt` | string, null | the input of the engine |

### proteins

One row per protein.

| Column | Type | Meaning |
| --- | --- | --- |
| `protein_id`, `uniprot` | string, string null | `uniprot` is set for AlphaFold DB names such as `AF-P00533-F1-model_v4` |
| `source_path`, `structure_file` | string | the input file, and its copy in the results folder |
| `receptor_sha256` | binary(32) | checksum of the receptor given to the engine |
| `n_pockets`, `n_pockets_docked` | int16 | pockets found by P2Rank, and pockets docked |
| `status`, `error` | string, string null | `ok`, or `no_pockets` if P2Rank found none |

### pockets

Every P2Rank pocket, docked or not.

| Column | Type | Meaning |
| --- | --- | --- |
| `protein_id`, `pocket`, `name` | string, int16, string | the P2Rank rank and name, such as `pocket1` |
| `score`, `probability` | float32, float32 null | P2Rank score and probability |
| `center_x`, `center_y`, `center_z` | float32 | pocket centre, the centre of the docking box |
| `size_x`, `size_y`, `size_z` | float32 | size of the docking box |
| `residue_ids` | string, null | residues lining the pocket, such as `A_101 A_103` |

### pocket_runs

One row per ligand and docked pocket.

| Column | Type | Meaning |
| --- | --- | --- |
| `protein_id`, `ligand_idx`, `ligand_id`, `pocket` | string, int32, string, int8 | |
| `status` | string | `ok`, `no_output`, `parse_error`, `engine_error` or `skipped` |
| `n_modes`, `best_affinity` | int8, float32 null | poses found, and the lowest Vina score in this pocket |
| `offset`, `length`, `raw_length`, `sha256` | | where the engine output is in the pose file |
| `seed`, `runtime_s`, `error` | int64 null, float32 null, string null | engine seed, seconds per ligand, error message |

### modes

One row per pose.

| Column | Type | Meaning |
| --- | --- | --- |
| `protein_id`, `uniprot`, `ligand_idx`, `pocket`, `mode` | | |
| `affinity` | float32 | Vina score |
| `rmsd_lb`, `rmsd_ub` | float32 | RMSD lower and upper bound to mode 1, as Vina reports them |
| `block_offset`, `block_length`, `raw_offset`, `raw_length` | | where the pose is in the pose file |

### pairs

The highest-affinity pose of each ligand in each protein.

| Column | Type | Meaning |
| --- | --- | --- |
| `protein_id`, `uniprot`, `ligand_idx`, `ligand_id` | | |
| `vina` | float32 | lowest Vina score. NaN without a pose |
| `best_pocket`, `best_mode` | int8 | where the highest-affinity pose is. -1 without a pose |
| `rmsd_lb`, `rmsd_ub` | float32 | of that mode |
| `pb_status` | string, null | PoseBusters status of the highest-affinity pose |
| `top_offset`, `top_length`, `top_raw_length`, `top_sha256` | | where its SDF is in the pose file |
| `sdf_status` | string | `ok`, `convert_failed` or `no_pose` |

`Results.pairs()` and the DuckDB view `pairs` add `ligand_efficiency`, which is `-vina / n_heavy`. With PoseBusters
results they also add `pb_valid`.

### posebusters

Each current protein file contains one logical record per `(protein_id, ligand_idx, pocket, mode)`.
The `protein_id` must match the file name without the `.parquet` suffix. Each `ligand_idx` must identify the
stored `ligand_id` in the run's ligand table. Required fields cannot be null. Fractional indices and
masks are rejected before rounding. The `-1` values for an absent pose remain valid.
Identical records in older files count once, in first occurrence order.
Equality covers every column in the schema below, including masks, runtime and diagnostics, after
conversion to the declared types. Two nulls compare equal, as do two stored NaNs. A null and a NaN
are different. Numeric comparisons use no tolerance.

See [resolving conflicting checks](posebusters.md#conflicting-checks) for recovery.

Written by `pocketvina bust` or `posebusters=True`. See [PoseBusters checks](posebusters.md).

| Column | Type | Meaning |
| --- | --- | --- |
| `protein_id`, `uniprot`, `ligand_idx`, `ligand_id`, `pocket`, `mode` | | the pose checked. -1: no pose |
| `pb_config`, `pb_version` | string | PoseBusters configuration and version |
| `pb_status`, `pb_valid` | string, bool null | `valid`, `invalid`, `timeout`, `error`, `convert_failed` or `no_pose` |
| `pb_mask`, `pb_na_mask` | int32 | bit *b* set: check *b* passed, or gave no result |
| `failed_checks` | string, null | names of the failed checks, comma-separated |
| `n_heavy_docked`, `runtime_s`, `error` | int16 null, float32 null, string null | |

## Pose files

`poses/<protein_id>.poses` holds all poses of one protein, in the PVATLAS1 format. Part A has the highest-affinity
pose of every ligand as SDF, highest-affinity first. Part B has every engine output as PDBQT, with all modes. The
offset columns of the tables point into this file. `Results` reads the poses for you with `top_sdf()`, `pose_block()`
and `pose_model()`.

## SAS points

`sas/<protein_id>.json.gz` holds P2Rank's solvent accessible surface (SAS) points of one protein: the points around
the protein that P2Rank scores to find the pockets. The file is gzipped JSON:

```text
{"protein": "1fbl",
 "pockets": {"1": [[x, y, z, score], ...], "2": [...]},
 "other_pockets": {"3": [...], "4": [...]},
 "rest": [[x, y, z, score], ...]}
```

- `pockets`: the points of each docked pocket, by P2Rank rank. The coordinates have 2 decimals, the score 3.
- `other_pockets`: the points of P2Rank's other pockets, and `rest` the points in no pocket. Their coordinates have 1
  decimal, the score 2.

The coordinates are in Å, in the frame of the input structure. The score is P2Rank's score of the point, from 0 to 1.
A run writes the file when it runs P2Rank. A protein docked into the pockets of a CSV file has none, nor do the
proteins of older results. The PocketVina Atlas has the same files, `sas/<UniProt>.json.gz`, with `uniprot` instead
of `protein`. The SAS button of the 3D page draws the points ([3D views](visualisation.md)).

## The "files" format

`pocketvina dock --format files` writes the output folder of PocketVina 0.1. It is also the default of
`PocketVinaConfig`, for scripts written for 0.1. The folder has one PDBQT and JSON file per ligand and pocket, and
`combined_results.csv`. This format does not resume and has no PoseBusters step. `pocketvina import-legacy`
converts it into a results folder ([Migrating from PocketVina 0.1](migrating.md)).
