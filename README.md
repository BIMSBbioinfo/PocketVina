<h1 align="center">PocketVina</h1>

<p align="center">
  <a href="https://www.arxiv.org/abs/2506.20043"><img src="https://img.shields.io/badge/arXiv-preprint-B31B1B?style-for-the-badge&logo=arXiv"/></a>
  <a href="https://bioinformatics.mdc-berlin.de/PocketVina/"><img src="https://img.shields.io/badge/Docs-Documentation-0A7BBB?style-for-the-badge&logo=readme"/></a>
  <a href="https://pocketvina-atlas.mdc-berlin.de/"><img src="https://img.shields.io/badge/PocketVina_Atlas-Database-0F766E?style-for-the-badge&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjIgMC41IDE5LjUgMjIuNSIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjRkZGRkZGIiBzdHJva2Utd2lkdGg9IjIuMSIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48Y2lyY2xlIGN4PSIxMSIgY3k9IjEwIiByPSI2LjIiLz48cGF0aCBkPSJNNC44IDEwaDEyLjQiLz48ZWxsaXBzZSBjeD0iMTEiIGN5PSIxMCIgcng9IjIuNSIgcnk9IjYuMiIvPjxwYXRoIGQ9Ik0xNi40IDNBOC45IDguOSAwIDAgMSA1LjcgMTcuMSIvPjxwYXRoIGQ9Ik0xMSAxOC45djIuNk03LjYgMjEuNWg2LjgiLz48L3N2Zz4K"/></a>
  <a href="https://pypi.org/project/pocketvina/"><img src="https://img.shields.io/pypi/v/pocketvina?label=PyPI&color=3775A9&logo=pypi&logoColor=white"/></a>
  <a href="https://forms.gle/e3ovm1N9jzoCRU576"><img src="https://img.shields.io/badge/Google_Forms-Feedback-E8710A?style-for-the-badge&logo=googleforms"/></a>
  <a href="https://hub.docker.com/r/asarigun/pocketvina"><img src="https://img.shields.io/badge/Docker-Image-2496ED?style-for-the-badge&logo=docker"/></a>
  <a href="https://www.youtube.com/watch?v=n8-YKOTvHGs"><img src="https://img.shields.io/badge/YouTube-UI Demo-FF0000?style-for-the-badge&logo=youtube"/></a>
  <a href="https://colab.research.google.com/github/BIMSBbioinfo/PocketVina/blob/main/notebooks/quickstart_colab.ipynb"><img src="https://img.shields.io/badge/Google_Colab-Tutorial-F9AB00?style-for-the-badge&logo=googlecolab"/></a>
  <a href="https://colab.research.google.com/github/BIMSBbioinfo/PocketVina/blob/main/notebooks/atlas_colab.ipynb"><img src="https://img.shields.io/badge/Google_Colab-Atlas-F9AB00?style-for-the-badge&logo=googlecolab"/></a>
  <a href="https://zenodo.org/records/15733460"><img src="https://img.shields.io/badge/Zenodo-Dataset & Raw Results-1682D4?style-for-the-badge&logo=zenodo"/></a>
  <a href="https://adoptium.net/"><img src="https://img.shields.io/badge/Java-17--25-007396?logo=openjdk" alt="Java 17–25"/></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.12+-3776AB?logo=python" alt="Python 3.12+"/></a>
  <a href="https://www.khronos.org/opencl/"><img src="https://img.shields.io/badge/OpenCL-1.2%20%7C%203.0-4FC08D?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIxLjUiPjxyZWN0IHg9IjMiIHk9IjMiIHdpZHRoPSIxMCIgaGVpZ2h0PSIxMCIgcng9IjEuNSIvPjxwYXRoIGQ9Ik02IDB2M200LTN2M002IDEzdjNtNC0zdjNNMCA2aDNtLTMgNGgzbTEwLTRoM20tMyA0aDMiLz48cGF0aCBzdHJva2Utd2lkdGg9IjIiIGQ9Ik01LjUgNi41aDJtMSAwaDJtLTUgM2gybTEgMGgyIi8%2BPC9zdmc%2B" alt="OpenCL 1.2 and 3.0"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBzdHJva2Utd2lkdGg9IjEuNSIgZD0iTTggMXYxMy41TTQuNSAxNC41aDdNMiAzLjVoMTIiLz48cGF0aCBkPSJNLjUgOS41bDMtNiAzIDZtMyAwIDMtNiAzIDYiLz48cGF0aCBmaWxsPSJ3aGl0ZSIgZD0iTS41IDkuNWEzLjI1IDMuMjUgMCAwIDAgNiAwem05IDBhMy4yNSAzLjI1IDAgMCAwIDYgMHoiLz48L3N2Zz4=" alt="MIT License"/></a>
</p>

<p align="center">
  <a href="https://bioinformatics.mdc-berlin.de/PocketVina/installation.html#linux-with-nvidia-or-amd"><img src="https://wsrv.nl/?url=https://img.shields.io/badge/Linux_x86__64-_-507600%3Flogo%3Dlinux%26logoColor%3Dwhite&amp;w=105&amp;h=20&amp;fit=cover&amp;a=left&amp;dpr=8&amp;output=png" width="105" alt="Linux x86_64"/><img src="https://wsrv.nl/?url=https://img.shields.io/badge/NVIDIA-507600%3Flogo%3Dnvidia%26logoColor%3Dwhite&amp;w=66&amp;h=20&amp;fit=cover&amp;a=right&amp;dpr=8&amp;output=png" width="66" alt="NVIDIA"/></a>
  <a href="https://bioinformatics.mdc-berlin.de/PocketVina/installation.html#macbook-and-other-apple-silicon-macs"><img src="https://img.shields.io/badge/macOS_14+-Apple_silicon-303238?logo=apple&logoColor=white" alt="macOS 14+ on Apple silicon"/></a>
</p>

<p align="center">
  <a href="https://github.com/BIMSBbioinfo/PocketVina/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/BIMSBbioinfo/PocketVina/ci.yml?branch=main&label=tests&logo=githubactions&logoColor=white"/></a>
  <a href="https://github.com/BIMSBbioinfo/PocketVina/actions/workflows/engine.yml"><img src="https://img.shields.io/github/actions/workflow/status/BIMSBbioinfo/PocketVina/engine.yml?branch=main&label=engine%20build&logo=githubactions&logoColor=white"/></a>
  <a href="https://github.com/BIMSBbioinfo/PocketVina/actions/workflows/notebook.yml"><img src="https://img.shields.io/github/actions/workflow/status/BIMSBbioinfo/PocketVina/notebook.yml?branch=main&label=notebook&logo=githubactions&logoColor=white"/></a>
  <a href="https://github.com/BIMSBbioinfo/PocketVina/actions/workflows/docs.yml"><img src="https://img.shields.io/github/actions/workflow/status/BIMSBbioinfo/PocketVina/docs.yml?branch=main&label=docs&logo=githubactions&logoColor=white"/></a>
</p>

<p align="center">
    GPU-accelerated protein-ligand docking with automated pocket detection, exploring through multi-pocket conditioning.
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BIMSBbioinfo/PocketVina/main/doc/assets/pocketvina_figure_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/BIMSBbioinfo/PocketVina/main/doc/assets/pocketvina_figure_light.svg" />
    <img src="https://raw.githubusercontent.com/BIMSBbioinfo/PocketVina/main/doc/assets/pocketvina_figure.png" alt="PocketVina: P2Rank finds the pockets, then each ligand is docked into several of them on the GPU" width="98%" />
  </picture>
</p>

PocketVina finds the pockets of each protein with P2Rank and docks every ligand into the best pockets on the GPU.

## Installation

```bash
pip install pocketvina
```

PocketVina 0.5.1 requires Python 3.12 or later. On Linux x86_64 and Apple silicon Macs
(macOS 14+), pip installs the native docking engine and Java 21 automatically.

See the [installation guide](https://bioinformatics.mdc-berlin.de/PocketVina/installation.html)
for GPU drivers and alternative installation methods.

## Citations

If you use PocketVina, please cite our [preprint](https://arxiv.org/abs/2506.20043):

```bibtex
@misc{sarigun2025pocketvinaenablesscalablehighly,
      title={PocketVina Enables Scalable and Highly Accurate Physically Valid Docking through Multi-Pocket Conditioning},
      author={Ahmet Sarigun and Bora Uyar and Vedran Franke and Altuna Akalin},
      year={2025},
      eprint={2506.20043},
      archivePrefix={arXiv},
      primaryClass={q-bio.QM},
      url={https://arxiv.org/abs/2506.20043},
}
```

PocketVina builds on P2Rank, QuickVina2-GPU, AutoDock Vina, PoseBusters, Mol\* and RDKit. Please cite them too: their
papers are on the [citing page](https://bioinformatics.mdc-berlin.de/PocketVina/citing.html).

## Getting started

- [Quick start](https://bioinformatics.mdc-berlin.de/PocketVina/quickstart.html): dock the example proteins and ligands, then look at the results in 3D
- [Google Colab notebook](https://colab.research.google.com/github/BIMSBbioinfo/PocketVina/blob/main/notebooks/quickstart_colab.ipynb)
- [PocketVina Atlas](https://bioinformatics.mdc-berlin.de/PocketVina/atlas.html): a database of docking results of drugs against the whole human proteome, computed in advance; search, view and download them from Python
- [Command line](https://bioinformatics.mdc-berlin.de/PocketVina/cli.html)
- [Large screens on a cluster (SLURM)](https://bioinformatics.mdc-berlin.de/PocketVina/hpc.html)

## Benchmarks

The benchmark data and results are on [Zenodo](https://zenodo.org/records/15733460). The code to reproduce them is in
[benchmark/](benchmark/README.md).

## Documentation

The [documentation](https://bioinformatics.mdc-berlin.de/PocketVina/) was generated with
[Sphinx](https://www.sphinx-doc.org) from the Markdown pages in [docs/](docs/index.md), using MyST-Parser and the
Furo theme. To build it locally:

```bash
pip install -r docs/requirements.txt
sphinx-build docs docs/_build/html
```

## Contact

For questions and bug reports, open an [issue](https://github.com/BIMSBbioinfo/PocketVina/issues) or start a
[discussion](https://github.com/BIMSBbioinfo/PocketVina/discussions). If a protein you expected is missing, or
something in the results or the Atlas looks wrong, tell us in the
[feedback form](https://forms.gle/e3ovm1N9jzoCRU576).

## License

PocketVina is released under the MIT License ([LICENSE](LICENSE)). The docking engine is based on AutoDock Vina and
QuickVina2-GPU-2.1 and keeps their Apache License 2.0. The licence texts of the engine's parts are in
[LICENSES/](LICENSES). The bundled Mol\* viewer is MIT licensed. The data of the PocketVina Atlas has its own licence:
see the [citing page](https://bioinformatics.mdc-berlin.de/PocketVina/citing.html#licences).
