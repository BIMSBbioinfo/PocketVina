# Changelog

## 0.5.1

### Changed

- [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") bounded the queue of completed Atlas calls so a slow writer
  cannot leave an unlimited number of results in memory. Cancellation releases waiting workers
  ([#44](https://github.com/BIMSBbioinfo/PocketVina/pull/44)).
- [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") limited ranked queries before loading rows
  into pandas and restricted the results page to the checks it displays. CSV, SDF and PDBQT exports
  now process records in batches ([#43](https://github.com/BIMSBbioinfo/PocketVina/pull/43)).
- The PyPI release workflow downloads the built packages with `actions/download-artifact` 8.0.2
  ([#50](https://github.com/BIMSBbioinfo/PocketVina/pull/50)).

### Fixed

- Pose reads and 3D views reject results that change during a forced reimport. PoseBusters reports
  missing required columns and invalid numeric validity flags. The protein load timeout also covers
  waiting for a new worker to initialize before transferring a large input
  ([#52](https://github.com/BIMSBbioinfo/PocketVina/pull/52)).
- `pocketvina.io.write_table()` rejects invalid numeric `pb_valid` values before replacing an
  existing file. This also applies to pandas, NumPy and Arrow inputs.
- Atlas releases partial outputs after worker errors, discards pending retries on cancellation
  and stops workers if Ctrl-C interrupts shutdown
  ([#44](https://github.com/BIMSBbioinfo/PocketVina/pull/44)).
- [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") made PoseBusters readers count identical
  checks once and report conflicting records. He also bounded retries when workers fail to load a
  protein and protected existing CSV files when an export fails
  ([#43](https://github.com/BIMSBbioinfo/PocketVina/pull/43)).
- Rankings skip missing scores. DuckDB reads paths containing `[`, `?` or `*` literally.
  The results page works with pandas 3 and DuckDB 1.3.2.
- Open results refresh replaced pose files and ligand indices. Saved selections ask you to select again
  if their source changes. Checked DuckDB connections keep ligand metadata, scores and checks together.
- Results reject checks for the wrong ligand, missing required values and fractional indices or masks.
  If a protein is replaced during an export, the previous CSV stays in place. The `query --csv`
  command also preserves existing files on write failure, including compressed CSV files.

### Contributors

Thanks to [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") for the ranking, export, PoseBusters
and Atlas worker queue improvements.

## 0.5.0

### Added

- `pip install pocketvina` installs the native docking engine and Java 21 on Linux x86_64 and Apple silicon Macs.
  An explicit `JAVA_HOME` takes precedence. The `mac`, `nvidia` and `amd` extras are optional aliases.
- The Linux wheel includes the OpenCL loader. The GPU vendor's OpenCL driver is still required.
- Apple silicon wheels target macOS 14 and later. The Linux engine selects NVIDIA first, then AMD
  (experimental, untested on hardware). Set `POCKETVINA_GPU_VENDOR` to select a vendor explicitly.
- `pocketvina setup gpu` checks the OpenCL platform, device and command queue.
- [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") added CI checks that install a wheel built
  from the source distribution on Python 3.12–3.14 and import Open Babel and RDKit in either order
  ([#38](https://github.com/BIMSBbioinfo/PocketVina/pull/38)).
- [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") moved the Linux and Apple silicon wheel builds
  to a shared `uv` setup and pinned GitHub Actions dependencies. CI now tests the same wheel on
  Python 3.12, 3.13 and 3.14 before uploading it for each platform
  ([#42](https://github.com/BIMSBbioinfo/PocketVina/pull/42)).

### Changed

- [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") added pandas 3 support while preserving the
  Parquet format and the distinction between missing text (`None`) and empty strings
  ([#38](https://github.com/BIMSBbioinfo/PocketVina/pull/38)). PocketVina now requires Python 3.12 or
  later, pandas 3.1.2 or later and PyArrow 23 or later.
- Benchmark summaries now list targets without a finite RMSD and report success rates across all planned
  targets alongside the existing results for targets with an RMSD.

### Fixed

- The OpenCL engine assigns one work-item to each search and ignores kernels cached by the previous
  implementation. The default kernel cache now accounts for the GPU vendor setting.
- CSV exports in files mode keep ligand identifiers such as `state-1` and `state-1-results` distinct.
  Docking stops before a conflicting file name can cause one result to overwrite another.
- If an Atlas archive lacks poses for the best pocket, `atlas.select(protein, ligand, pocket="all")`
  can still return poses from other pockets. It warns and lists missing scored pockets in
  `selection.unavailable_pockets`. Requesting the missing best pocket still raises an error.
- [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") reported missing 3D viewer files in
  Docker builds ([#29](https://github.com/BIMSBbioinfo/PocketVina/pull/29)) and added a check that
  loads them from the installed package ([#38](https://github.com/BIMSBbioinfo/PocketVina/pull/38)).
  [#39](https://github.com/BIMSBbioinfo/PocketVina/pull/39) added the files to the wheel.
- [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") fixed how Atlas recovers unreadable cached files
  ([#41](https://github.com/BIMSBbioinfo/PocketVina/pull/41)). Atlas tries one fresh download and checks
  the JSON or requested Parquet columns before replacing the cached file. If a SAS or ChEMBL file list
  fails to refresh, Atlas can retry on a later call in the same session.

### Contributors

Thanks to [@enesmizrak](https://github.com/enesmizrak "Enes Mizrak") for the packaging, compatibility and Atlas fixes.

## 0.4.9

### Added

- Where the *Across proteins* line of an `Atlas.show()` page gives a shared rank without saying how many proteins
  tie, a note under it says why: the drug's page holds only its best targets, and the tie reaches the last of them.
  Every drug page of a release ends in such a block, so the note is not rare: about one in seven of the proteins a
  drug page ranks sits in it.

### Fixed

- The *Across proteins* line of an `Atlas.show()` page no longer says that the last protein a drug's page lists
  ties with no other (*#200*): the page cannot see past its last row, so the line gives the shared rank without a
  count, as it already did for a block cut at its end.
- In the page of `Results.show()` and `Atlas.show()` in a window as narrow as a phone's, the 3D view no longer
  keeps an empty light box. It stood where the browser left the legend's mirror image unpainted.
- [@chenyangsu](https://github.com/chenyangsu "Chen-Yang Su") fixed how `pocketvina dock --config run.toml`
  handles `pockets_dir` and added regression tests ([#34](https://github.com/BIMSBbioinfo/PocketVina/pull/34)).
  Relative paths now resolve from the TOML file's directory, `~` expands to the home directory, and
  non-string values produce a configuration error instead of a traceback.

### Contributors

Thanks to [@chenyangsu](https://github.com/chenyangsu "Chen-Yang Su") for the configuration fix and regression tests.

## 0.4.8

### Fixed

- The *Across proteins* line of an `Atlas.show()` page gives the shared rank of a tie block, as the rest of the page
  and the Atlas website do: a protein whose Vina score other proteins share is *tied 83rd of 18,713 docked proteins
  for this compound (22 proteins tie)*, not *#86*. The count follows the rank where the drug's page holds the whole
  block; the page reads only the drug's best targets, so where the block runs past them the rank stands on its own
  (*tied 172nd of 18,713 docked proteins for this compound*).

## 0.4.7

### Added

- A *Feedback* link in the top bar of the page of `Results.show()` and `Atlas.show()`, and in the README and the
  documentation: the form to write to when a protein is missing or something looks wrong. The Atlas website links to
  the same form. It is a plain link that opens in a new tab, so the page stays one self-contained file.

### Fixed

- A rank in the page of `Results.show()` and `Atlas.show()` no longer breaks a tie by ligand or protein id: pairs
  with the same Vina score get the same rank, the smallest of their block, and the page says how many tie
  (*rank 1 (3 tie) of 18,713*). The *top x%* of a pair comes from the middle of its block. The rank in the *#*
  column of *Top hits* separates thousands like the rank line below it (*12,345 (1,234 tie)*). On a page of docking
  results the *Across proteins* line counts the tie too (*tied 1st of 18713 docked proteins … (479 proteins tie)*);
  on an Atlas page it keeps its wording, because the drug's page holds only its best targets.

## 0.4.6

### Fixed

- `Atlas.show()` over the internet shows the site's current SAS points and ChEMBL values, not older ones in the cache.

## 0.4.5

### Fixed

- The sdist and the wheel have the licence texts of the parts that are not PocketVina's own, in `LICENSES/`: AutoDock
  Vina and QuickVina2-GPU-2.1 (Apache License 2.0), nlohmann/json (MIT) and Boost, which the prebuilt engine has
  compiled in (Boost Software License 1.0).
- The licence in the package metadata lists all licences of the package, `MIT AND Apache-2.0 AND BSL-1.0 AND 0BSD`
  (0BSD: tslib in the Mol\* bundle), instead of only `MIT`.
- The engine builds from source with Boost 1.85 or newer, without a patched Boost header and without the deprecated
  Boost.Timer headers.
- The engine source files that differ from QuickVina2-GPU-2.1 say that they were modified, as the Apache License 2.0
  asks.
- P2Rank 2.5.1 fails on Java 26 and later with `Unsupported class file major version`. Runs and
  `pocketvina setup p2rank` now check for Java 17 to 25 and say how to get it, and the install commands ask for
  `"openjdk>=17,<26"`.

## 0.4.4

### Changed

- In the page of `Atlas.show()`, *ChEMBL Strict* also counts mechanisms that ChEMBL records on a salt or alternative
  form of the drug, as the Atlas website now does.

## 0.4.3

### Added

- In the page of `Atlas.show()`, each drug in *Top hits* has the Atlas website's two ChEMBL values, *ChEMBL Strict*
  and *ChEMBL Complete*, with links to ChEMBL. `Atlas.download()` copies the records of *ChEMBL Complete* too.

### Fixed

- After the Atlas website updates its SAS points or ChEMBL records, `Atlas.show()` shows them and `Atlas.download()`
  copies them, without clearing `~/.cache/pocketvina/atlas` first.

## 0.4.2

### Fixed

- In the page of `show()`, the residues of a protein chain named L are no longer taken for the ligand. Their
  interaction lines and types, labels and names on hover were missing, and a clicked one was drawn in the ligand's
  colour. After such a click, another mode put the focus on the ligand and drew it, also with Ligand off.

## 0.4.1

### Fixed

- In the page of `show()`, after a click on the ligand in the 3D view, switching Ligand off under the legend hides
  the ligand also right after another change, e.g. another mode, pocket or ligand, or the theme. The ligand and the
  residues around it stayed drawn.

## 0.4.0

### Added

- A docking run keeps P2Rank's solvent accessible surface (SAS) points of each protein, in
  `sas/<protein_id>.json.gz` of the results folder. `Results.sas("1fbl")` reads them.
- In the page of `show()`, a SAS button before the pocket chips draws these points, coloured by P2Rank's score from
  green to red, larger in the pockets. Pages of the PocketVina Atlas have it too, also from a folder of
  `Atlas.download()`.
- Under the legend of the 3D view, Protein and Ligand hide or show the protein and the ligand. The protein's style
  (Cartoon, Surface, Sticks) is a small menu there, in place of the three buttons.

## 0.3.3

### Changed

- The figure on the [first page](index.md) of this documentation and in the README is readable in a dark theme too.
  On the first page its words can be selected.

### Fixed

- In the page of `show()`, after a click into the Download tab's Python lines, the arrow keys scroll them. They
  stepped through the modes and switched to the Selected pair tab.

## 0.3.2

### Changed

- The hint after a download in the page of `show()` says "If nothing was downloaded, downloads are blocked here: use
  the Python lines in the Download tab." Those lines select the pair shown and save it, e.g.
  `pair = pocketvina.select(protein="1fbl", ligand="molecule1")` and `pair.export(protein=True)` (`atlas.select` on
  a page of the PocketVina Atlas). The hint said "Nothing downloaded? Downloads are blocked here: in Python,
  pair.export() ...", also where the download worked (e.g. in a website's frame) and on pages with no `pair` in
  Python; the Download tab said only "In Python: pair.export() and pair.export(protein=True)."
- The hint after a download is up to 90% of the window wide, at most 640 px, and a click or tap hides it. It was at
  most half the window wide, so on a phone it took up to 9 lines. The Download tab's Python lines do not wrap: a line
  too long for its box scrolls sideways. A copy button next to "In Python:" copies both lines.
- The tabs of the page wrap to a second row where the side panel is too narrow for them, e.g. in a window 320 px or
  900 px wide. They made the page wider than the window.

## 0.3.1

### Added

- `pair.export(protein=True)` also writes the protein the poses were docked into, as a PDB file next to the poses,
  and returns both paths. `pair.export(ligand=False, protein=True)` writes only the protein. `pair.export_protein()`
  still works.
- `atlas.download()` also copies the release's `LICENSE` (the licence of the Atlas data) into the folder. A release
  without one is downloaded as before.

### Changed

- With `theme="dark"` the page of `show()` is dark from the start, not white until its script has loaded.
- The hint after a download in the page of `show()` says "Nothing downloaded? Downloads are blocked here: in Python,
  pair.export() writes the poses and pair.export(protein=True) the protein too." It said "This notebook blocks
  downloads: use pair.export() in Python.", also outside notebooks, and named no way to save the protein. The
  Download tab names `pair.export(protein=True)` instead of `pair.export_protein()`.
- `pair.export("out/")` and `pair.export_protein("out/")`, a path that ends in "/", write into the folder `out`,
  made if needed. They wrote a file named `out`.
- A path without an extension is a folder too: `pair.export("poses")` and `pair.export_protein("poses")` write into
  the folder `poses`, made if needed, as `pocketvina atlas export --out poses` does. They wrote a file named `poses`
  (such a file, written before, is now an error that says so, and is kept). A file whose extension is not its
  format's is an error, and nothing is written: `pair.export("abl1.pdb")` (and `--out abl1.pdb`) says "poses are
  written as SDF; use a .sdf name, ..."; it wrote SDF poses into `abl1.pdb`. The protein's file must end in `.pdb`.
- The PocketVina Atlas is read faster over the internet, most of all far from its server (e.g. in Colab). Connections
  to the server stay open and are reused, nearby parts of a file come in one request, and parts read once are kept in
  memory, so a page shown again needs no request. `pair.show()` of the documentation example took 10 s in Colab
  before. With 110 ms added to every round trip to the server, `select()` and `show()` of that example now take
  2 s instead of 9 s.
- `show()` builds its page faster (the page's data is compressed at a lower level; the page is a little larger).
- What a selection shows (`pair` in a notebook or a console) and the page of `show()` use the words of the Atlas
  website: "highest-affinity pose" instead of "best pose". The column "best Vina (kcal/mol)" of a selection is now
  "lowest Vina score (kcal/mol)", the column "Best poses" of the page's Pockets tab is now "Highest-affinity poses",
  and a page that lists only some ligands says "The top 100 of ..." instead of "The best 100 of ...". The label of
  `viz.show_modes` with py3Dmol says "lowest Vina score" instead of "best".
- The [Atlas page](atlas.md) of this documentation goes step by step and shows the real output of each step,
  with the 3D page of ABL1 and imatinib.
- The pages [Getting started](quickstart.md), [3D views](visualisation.md), [PoseBusters checks](posebusters.md),
  [Results format](output-format.md) and [Installation](installation.md) also show their code one step at a time,
  each step with its own sentence.
- Messages, log lines and the docstrings of the [Python API](api.md) say "highest-affinity" or "lowest Vina
  score" where they said "best" for affinity. `pocketvina dock` and `pocketvina info` print
  "highest-affinity poses: ..." instead of "best poses: ...", and `execute_docking()`, when it shows only some
  of the run's pairs, ends with "The top 50 of ..." instead of "Best 50 of ...". `pocketvina info --json` is
  unchanged.

## 0.3.0

### Added

- `pocketvina.Atlas` reads the PocketVina Atlas, a database of docking results of drugs against the human proteome,
  computed in advance. It gives search, protein and drug identifiers, the best scores of a protein or a drug, and `select()` with
  the same `show()`, `bust()`, `export()` and `export_protein()` as for a run. `show()` draws a protein's page, and
  `download()` copies some proteins for offline use ([PocketVina Atlas](atlas.md)).
- The `pocketvina atlas` command with `search`, `show`, `export` and `download` ([Command line reference](cli.md)).
- An example script, `example/atlas.py`, and a Colab notebook for the Atlas. Neither needs a GPU.

### Removed

- The benchmarks page. How to reproduce the benchmarks is in
  [benchmark/README.md](https://github.com/BIMSBbioinfo/PocketVina/blob/main/benchmark/README.md).

## 0.2.1

### Changed

- The release workflow now publishes PocketVina to PyPI automatically. The README links to PyPI,
  the documentation and the test results. The docking code is unchanged from 0.2.0.

## 0.2.0

### Added

- `output_format="atlas"` writes one resumable results folder per run, with Parquet tables and one pose file per
  protein. Several jobs can write into the same folder ([Results format](output-format.md)).
- `execute_docking()` shows the best scores at the end. `best_scores()`, `show()` and `select()` work on the run,
  and `Results` gives the same methods for an earlier run ([Getting started](quickstart.md)).
- `show()` draws the results like the protein page of the PocketVina Atlas ([3D views](visualisation.md)).
- PoseBusters checks of selected poses, of a whole run, or during docking ([PoseBusters checks](posebusters.md)).
- Several engines per GPU, and several GPUs in one run ([GPUs and GPU sharing](gpu-sharing.md)).
- The `pocketvina` command with `dock`, `bust`, `show`, `export`, `info`, `query`, `import-legacy`,
  `setup p2rank` and `bench gpu` ([Command line reference](cli.md)).
- Seeded runs: the same seed gives the same poses again.
- `top_pockets` and `pockets` choose the pockets. `pockets_dir` docks into pockets that P2Rank found before.
- mmCIF and PDBQT structures, also gzipped.
- A Colab notebook, these pages and a conda recipe.

### Changed

- PocketVina is on PyPI: `pip install pocketvina` installs everything and compiles nothing. P2Rank is downloaded at the first run, and no
  environment variables need to be set ([Installation](installation.md)).
- The pip package is now `pocketvina`. Uninstall `pocketvina-gpu` first ([Migrating from PocketVina 0.1](migrating.md)).
- Ligands are docked from their largest fragment. `ligand_prep="legacy"` restores the preparation of 0.1.
- The engine compiles its GPU code on first use into `~/.cache/pocketvina` and never writes into the installation.
- Importing `pocketvina` no longer changes environment variables.
- PocketVina checks available GPU memory and can retry with fewer concurrent engines.
- The Docker image uses `P2RANK_HOME` to locate P2Rank.

## 0.1.0

The [first release](https://github.com/BIMSBbioinfo/PocketVina/releases/tag/v0.1.0) used P2Rank to find
protein pockets and docked ligands into multiple pockets on the GPU.
