# Benchmark results

All benchmark data and results of the paper, including TargetDock-AI, are on
[Zenodo](https://zenodo.org/records/15733460).

To reproduce a benchmark, go into its folder under `benchmark/` and run `main.py`. The folders are `astex`,
`dockgen`, `pdbbind` and `posebuster`:

```bash
cd benchmark/astex
python main.py
```

The published results were computed with PocketVina 0.1. To use its ligand preparation, set
`ligand_prep="legacy"` in `PocketVinaConfig`.

All four benchmarks use RDKit to compute symmetry-corrected heavy-atom RMSD in angstroms.
They match atoms by element and connectivity, ignoring bond order, and keep both poses in
their original coordinate frame. A candidate is skipped with a diagnostic if the graphs
differ or the full symmetry search would exceed the limit of 2,000,000 mapped atom indices.
