# PoseBusters checks

[PoseBusters](https://github.com/maabuu/posebusters) tests whether a docked pose is physically plausible. It checks
bond lengths and angles, flat rings, stereochemistry, clashes, the ligand's energy and its contacts with the protein.
PoseBusters is installed with PocketVina. Docking does not run it unless you ask for it.

## One pair

`bust()` checks the poses you picked with `select()`. Pick the highest-affinity pose of a protein and ligand:

```python
pair = pocketvina.select(protein="1fbl", ligand="molecule1")
```

Check it:

```python
pair.bust()
```

To check all modes of the pocket of the highest-affinity pose, pick them with `mode="all"`:

```python
pair = pocketvina.select(protein="1fbl", ligand="molecule1", mode="all")
```

Check them, with 4 processes at a time:

```python
checks = pair.bust(workers=4)
```

The modes that pass every check:

```python
checks[checks.pb_valid]
```

`bust()` returns a table with one row per selected pose. Nothing is written to disk. The main columns:

- `pb_valid`: true if every check passed
- `pb_status`: `valid`, `invalid`, or why the pose was not checked
- `failed_checks`: the names of the checks that failed
- then one column per check: passed, failed, or empty if it does not apply

## A whole run

`pocketvina bust` checks the poses of a whole results folder. Without `--select`, it checks the highest-affinity
pose of every ligand:

```bash
pocketvina bust --results results
```

With `--select top_k --top-k 3`, it checks the 3 highest-affinity modes of every ligand. `--overwrite` checks the
proteins again:

```bash
pocketvina bust --results results --select top_k --top-k 3 --overwrite
```

With `--select per_pocket --top-k 1 --protein 1fbl`, it checks the highest-affinity mode of every ligand in each
pocket, only in protein 1fbl:

```bash
pocketvina bust --results results --select per_pocket --top-k 1 --protein 1fbl --overwrite
```

The checks are saved in the results folder, in `tables/posebusters/`. Proteins that were checked already are
skipped, so you can run `bust` again after docking more proteins.

| Option | Meaning | Default |
| --- | --- | --- |
| `--select best` | the highest-affinity pose of each ligand | `best` |
| `--select top_k --top-k K` | the K highest-affinity modes of each ligand, over all pockets | |
| `--select per_pocket --top-k K` | the K highest-affinity modes of each ligand in each pocket | |
| `--config dock` | PoseBusters configuration: `dock`, `dock_fast`, ... | `dock` |
| `--workers N` | worker processes | the CPUs, at most 16 |
| `--timeouts 30,300` | seconds per pose for each try. A pose that takes longer is tried once more, then saved as `timeout` | `30,300` |
| `--overwrite` | check proteins again | |
| `--protein P` | only this protein. Can be given more than once | all |

You can also check while docking. Add `--posebusters`, or set `posebusters=True` in `PocketVinaConfig`. The CPUs
then check each protein while the GPU docks the next one:

```bash
pocketvina dock --proteins example/proteins --ligands example/ligands.txt --out results --posebusters
```

In Python, `bust_results` checks a whole run. It returns the protein ids checked:

```python
from pocketvina import bust

bust.bust_results("results", select="best", workers=4)
```

Outside Linux, put this code under `if __name__ == "__main__":` in a script.

`posebusters` reads the saved checks of one protein, here with a few of their columns:

```python
from pocketvina.io.results import Results

pb = Results("results").posebusters("1fbl")
pb[["ligand_id", "pocket", "mode", "pb_status", "failed_checks"]]
```

## Protein loading and timeouts

Each worker has 600 seconds to load a protein. For a new worker this includes
waiting for it to finish initialization before sending the protein. The timer for a pose starts
after the worker confirms the load and receives the pose. A failed load does
not use up a pose retry. Disabling pose timeouts leaves the load limit in place.

For each protein, the workers share a limit of twice the smaller of the worker
count and the number of poses requiring checks. For example, two workers
checking 19 poses can have at most four failed loads. A single pose allows
two failed loads. A timeout, a rejected protein or a worker dying during
loading counts toward the limit. The count resets for the next protein.

Workers that loaded the protein successfully can finish the queue even when
the limit is reached. If none can continue, unresolved poses get `timeout`
when all loads timed out, or `error` if any load failed for another reason.
The `error` column records the cause. Completed results, `no_pose` and
`convert_failed` rows are preserved.

## Saved results

| `pb_status` | Meaning |
| --- | --- |
| `valid` | every check passed |
| `invalid` | at least one check failed. `failed_checks` names them |
| `timeout` | the last pose attempt timed out or repeated protein load timeouts prevented the check |
| `error` | PoseBusters failed. The `error` column has the message |
| `convert_failed` | the pose could not be turned into a molecule |
| `no_pose` | the ligand has no pose in this protein |

The columns `pb_mask` and `pb_na_mask` store each check as one bit: passed, or no result.
`Results("results").posebusters_checks("1fbl")` returns the check names in bit order.

(conflicting-checks)=
### Resolving conflicting checks

Each pose has one current check result. If rows disagree, identify another protein or ligand,
lack a required value, contain a fractional index or mask, or have a numeric `pb_valid` other than 0 or 1,
PocketVina raises `PoseBustersIntegrityError` (a `ValueError`) with the protein, file and pose key.
If a required column is missing, the error lists the missing names. Identical rows count once.
See the [stored fields](output-format.md#posebusters).

When writing a checks table with `pocketvina.io.write_table()`, use `True`, `False` or `None` for
`pb_valid`. If a numeric array contains a value such as `2` or `0.5`, the writer raises `ValueError`
and leaves the existing file unchanged.

A read checks every row and column of the selected current files, even for a limited ranking or
a page showing only the first few ligands. Stale and uncommitted parts are excluded. Reading
does not modify the files. To inspect the original rows, use
`pyarrow.parquet.read_table(path, partitioning=None)`. Scores without PoseBusters fields remain
available through `Results.best_scores()`.

A normal `bust` run reports a conflict before skipping existing checks. To replace the affected
protein's checks, choose the intended configuration and pose selection and request an overwrite.

```bash
pocketvina bust --results results --protein 1fbl --config dock --select best --overwrite
```

PocketVina validates new records before replacing the file. A failed validation leaves the old
file intact. In Python, use `overwrite=True`. A DuckDB connection keeps the checks it validated
when it opened together with the corresponding pairs and ligand metadata. Reconnect to see later changes.

### Querying saved checks

You can query the checks with DuckDB. The number of poses with each status:

```bash
pocketvina query --results results "SELECT pb_status, count(*) AS n FROM posebusters GROUP BY pb_status"
```

The poses that failed a check, with the names of the checks they failed (at most 20):

```bash
pocketvina query --results results "SELECT protein_id, ligand_id, pocket, mode, failed_checks FROM posebusters WHERE NOT pb_valid LIMIT 20"
```
