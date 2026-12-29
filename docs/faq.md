# FAQ

## Installation

### The engine finds no GPU, or P2Rank does not start

See [Troubleshooting](installation.md#troubleshooting) on the installation page.

### Can I use PocketVina without a GPU?

Docking needs a compatible OpenCL GPU. See the [platform table](installation.md#install-with-pip) for NVIDIA,
Apple silicon and AMD support. Reading results works without a GPU, for example on a laptop with a copy of the
results folder. This covers `Results`, `show()`, `bust()` and the commands `info`, `query`, `show` and `export`.

## Runs

### How do I resume a run that stopped?

Run the same command or code again with the same settings and ligand list. Proteins that are done are skipped,
and all others are prepared and docked.
For newly computed results, PocketVina verifies the structure and supplied pocket CSV contents before skipping.
Moving identical inputs or changing only gzip metadata is harmless. Older or imported results without stored input
identity are still skipped, with one warning per invocation that their identity could not be verified.

(receptor-models)=
### Why am I asked to extract one receptor model?

A PDB or PDBQT file may contain several alternative structures. Extract the model you want into its own file.
Include every atom in one numbered `MODEL` and `ENDMDL` pair, or omit both markers. PocketVina rejects repeated,
nested, incomplete or empty model blocks and atoms outside an explicit block. This also applies to gzipped
files, cached receptors and available inputs when resuming a run. Existing results remain readable.

The rigid engine needs PDBQT records without model markers and with LF line endings. PocketVina prepares
a temporary copy when a cached or database receptor needs these changes. The source file and the original
structure stored with Atlas results keep their original contents.

For mmCIF, Open Babel handles the original file. Only model markers retained in its PDB output can be
checked here. Use a single-model file for this format too.

### I changed a receptor or its supplied pocket centres

Use a new output directory (`--out`) to compute results for the changed inputs. Reusing a completed protein with a
known different structure, pocket CSV or pocket source stops the run and preserves its committed results.
`--force` does not bypass this identity check. With the same ligand list, completed proteins are retained even when
`--force` accepts changed settings. Missing inputs, malformed stored identities and unsupported identity versions
also stop reuse. Restore the original readable inputs or use a new output directory.

### The run stops with "... holds another run"

A results directory refuses different settings or ligands without `--force`. That option replaces the run
definition, but retains completed proteins when the ordered ligand IDs and input SMILES still map to the same
indexes. Changing a seed with `--force`, for example, leaves those proteins' original results in place. Remaining
proteins use the new settings, so results can mix settings.

If `--force` changes the ordered ligand IDs or input SMILES, it invalidates completion markers because the ligand
indexes changed, and requested proteins are docked again. It does not guarantee deletion of every old artifact.
To recompute **every requested protein** with new settings or changed inputs, use a **new output directory** with
`--out`. Force does not guarantee full recomputation or cleanup and does not bypass input-identity checks for
retained completed proteins. See the seed-change example in [Results format](output-format.md).

### The engine runs out of GPU memory

PocketVina retries a failed call with one engine less on that GPU. If the error `CL_MEM_OBJECT_ALLOCATION_FAILURE`
or `CL_OUT_OF_RESOURCES` remains, lower `--thread` to no less than 1000, or use `--procs-per-gpu 1`.

### Some ligands were not docked

This query lists the ligands that could not be prepared, and the reason:

```bash
pocketvina query --results results "SELECT ligand_id, status, error FROM ligands WHERE status <> 'ok'"
```

The engine docks only molecules made of C, N, O, S, P, F, Cl, Br and I.

### Why do two runs give different poses?

With the same seed, ligands, settings and engine, a run gives the same poses again, on any number of GPUs. Changing
`--seed`, `--thread`, the box or `--ligands-per-call` changes the poses. Different RDKit versions also build
different 3D starting structures, so a pip and a conda environment can give different scores.

### Which pocket was a ligand docked into?

The column `best_pocket` of `best_scores()` is the P2Rank rank of the pocket of the highest-affinity pose. The
`pockets` table has its centre, box size and residues ([Results format](output-format.md)).

### Do I need to clear a cache after an update?

No. After a driver or PocketVina update, the engine compiles its GPU code into a new folder under
`~/.cache/pocketvina/kernels/`. You can delete the old folders. A folder set with `POCKETVINA_KERNEL_CACHE` is the
exception: empty it yourself.

## Viewing and analysis

### The 3D page shows "Run this cell again to see the PocketVina 3D view."

Jupyter removes the page when a saved notebook is opened again. Run the cell again.

### A pocketvina.viz view stays empty

These views load Mol\* from the internet. Without internet access, use `backend="py3dmol"` or the 3D page of
`show()` ([3D views](visualisation.md)).

### Every pose is invalid in PoseBusters

The column `failed_checks` names the checks that failed. Docked poses often fail on clashes with the protein or on
the energy of the ligand. `select(..., mode="all").bust()` checks every mode of a pair, so you can find the modes
that pass ([PoseBusters checks](posebusters.md)).

### Can I still get combined_results.csv?

Yes. This command writes it from a results folder:

```bash
pocketvina export --results results --what all --format csv --out tables
```
