# Results format

A run with `output_format="atlas"` writes one results folder. This is the default of `pocketvina dock`. The folder
has Parquet tables with the scores and one compressed pose file per protein, as in the PocketVina Atlas.

## Results directory

A run writes this folder:

```text
results/
  MANIFEST.json                      the run: PocketVina version, settings, checksum of the ligand list
  initialization/ligands-<digest>-<uuid>.parquet
                                     retained immutable prepared-ligand snapshots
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

A protein is done when its `manifest/<protein_id>.json` exists. A resumed run checks its input identity before
skipping it. Newly computed proteins, including those with no pockets, store an input fingerprint in the manifest.

```json
{
  "summary": {
    "input_identity": {
      "version": 1,
      "structure_sha256": "<64 lowercase hexadecimal characters>",
      "pocket_source": "predicted",
      "pockets_sha256": null
    }
  }
}
```

`structure_sha256` hashes the input structure bytes, decompressing gzipped inputs first. Changing gzip metadata
alone does not change the identity. For supplied predictions, `pocket_source` is `"supplied"` and
`pockets_sha256` hashes the exact CSV bytes. Even formatting changes count. The identity contains no paths, so
moving identical input files preserves it. Predicted pockets use the structure identity together with the existing
run-level P2Rank settings. Resume validation does not run P2Rank again. This does not fingerprint the P2Rank
executable or model files. The separate `receptor_sha256` still identifies the prepared receptor given to the engine.

A changed structure, supplied CSV or pocket source stops reuse of known results. Missing or unreadable inputs,
malformed identities and unsupported identity versions also stop the run. Use a **new output directory** for changed
inputs. The `--force` option does not bypass this check or redock a retained completed protein. The existing committed results
are preserved. Inputs are also checked again after preparation and staging. A protein whose inputs changed during
preparation is left uncommitted for retry.

Older or imported protein manifests without the `input_identity` field remain readable and are skipped with one
warning per invocation that their input identity could not be verified. No current fingerprints are added to those
legacy manifests. A present but invalid field is an error. This extension changes neither the Parquet schemas nor
the PVATLAS1 pose format.

### Resuming and changing settings

`MANIFEST.json` records the prepared ligands and settings such as the box, seed,
pockets and P2Rank model. If the inputs and settings match, a resumed run
reuses completed proteins and processes the remaining ones. You can change
temporary folders, timeouts and NVIDIA scheduling options.

Changing settings or ligands requires a new output directory or `--force`.
With `--force`, PocketVina replaces the run definition. What happens to completed
proteins depends on the ordered ligand IDs and input SMILES.

- If they still map to the same indexes, completed proteins keep their original
  results. Other proteins use the new settings. This can mix results from
  different settings in one directory. The input checks above still apply.
- If the mapping changes, PocketVina removes completion markers so requested
  proteins run again. Other files from the previous run may remain.

To recompute **every requested protein**, use a **new output directory**.
For example, use separate folders to compare two seeds.

```bash
pocketvina dock --proteins proteins.txt --ligands ligands.csv --out results-seed-7 --seed 7
pocketvina dock --proteins proteins.txt --ligands ligands.csv --out results-seed-8 --seed 8
```

Using `--out results-seed-7 --seed 8 --force` would keep completed seed-7 results
if the ligand mapping was unchanged.

### Recovering prepared ligands

Copy the **whole results directory**, including `initialization/`. Each new
manifest references a verified snapshot through `initial_ligands.path` and
`initial_ligands.sha256`. The latter identifies the exact Parquet bytes.
The existing `ligands_sha256` covers the prepared values, including coordinates.

The snapshot is saved before the run manifest. If startup stops after the
manifest is published, the next task restores a missing `tables/ligands.parquet`
from that snapshot. Concurrent starters use the same prepared coordinates,
even when they generated different conformers. An invalid or missing referenced
snapshot or a conflicting table stops recovery. Older runs without a snapshot
can restore a missing table only if preparation reproduces the original digest.

Concurrent starts and forced replacements can leave extra snapshots on disk.
PocketVina keeps them to avoid deleting files another process may still need.
Do not run `--force` concurrently. Recovery covers process interruptions.
It cannot guarantee recovery after power loss.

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

### DuckDB

`Results.duckdb()` gives you a DuckDB connection with one view per table:

```python
con = res.duckdb()
```

Run SQL over these views. `.df()` gives the rows as a pandas DataFrame, here the 10 protein x ligand pairs with the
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
