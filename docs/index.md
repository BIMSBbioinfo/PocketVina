# PocketVina

<p align="center">
  <a href="https://www.arxiv.org/abs/2506.20043"><img src="https://img.shields.io/badge/arXiv-preprint-B31B1B?style-for-the-badge&logo=arXiv"/></a>
  <a href="https://github.com/BIMSBbioinfo/PocketVina"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style-for-the-badge&logo=github"/></a>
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
  <a href="https://github.com/BIMSBbioinfo/PocketVina/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBzdHJva2Utd2lkdGg9IjEuNSIgZD0iTTggMXYxMy41TTQuNSAxNC41aDdNMiAzLjVoMTIiLz48cGF0aCBkPSJNLjUgOS41bDMtNiAzIDZtMyAwIDMtNiAzIDYiLz48cGF0aCBmaWxsPSJ3aGl0ZSIgZD0iTS41IDkuNWEzLjI1IDMuMjUgMCAwIDAgNiAwem05IDBhMy4yNSAzLjI1IDAgMCAwIDYgMHoiLz48L3N2Zz4=" alt="MIT License"/></a>
</p>

<p align="center">
  <a href="installation.html#linux-with-nvidia-or-amd"><img src="https://wsrv.nl/?url=https://img.shields.io/badge/Linux_x86__64-_-507600%3Flogo%3Dlinux%26logoColor%3Dwhite&amp;w=105&amp;h=20&amp;fit=cover&amp;a=left&amp;dpr=4&amp;output=png" width="105" alt="Linux x86_64"/><img src="https://wsrv.nl/?url=https://img.shields.io/badge/NVIDIA-507600%3Flogo%3Dnvidia%26logoColor%3Dwhite&amp;w=66&amp;h=20&amp;fit=cover&amp;a=right&amp;dpr=4&amp;output=png" width="66" alt="NVIDIA"/></a>
  <a href="installation.html#macbook-and-other-apple-silicon-macs"><img src="https://img.shields.io/badge/macOS_14+-Apple_silicon-303238?logo=apple&logoColor=white" alt="macOS 14+ on Apple silicon"/></a>
</p>

PocketVina docks small molecules into proteins on the GPU using OpenCL. It finds the pockets of each protein with
[P2Rank](https://github.com/rdk/p2rank) and docks every ligand into several pockets. You get the highest-affinity pose
of each protein and ligand, a 3D view of the results and optional PoseBusters checks.

```{raw} html
:file: _static/pocketvina_figure.svg
```

## Install with pip

```bash
pip install pocketvina
```

From 0.5.0, PocketVina selects the GPU automatically on Linux x86_64 and Apple silicon Macs (macOS 14+).
Run `pocketvina setup gpu` to check your device.
See the [installation guide](installation.md) for requirements and the [quick start](quickstart.md) for examples.
Without a local GPU, you can run the quick start
in the
[Colab notebook](https://colab.research.google.com/github/BIMSBbioinfo/PocketVina/blob/main/notebooks/quickstart_colab.ipynb)
on a free GPU. The [PocketVina Atlas](atlas.md) is a database of docking results of drugs against the human
proteome, computed with PocketVina; you can search it from Python, no GPU needed. To cite PocketVina and the tools
it builds on, see [Citing and acknowledgements](citing.md).

## Contributing

The [changelog](changelog.md) lists what changed in each release and who contributed.
To submit a fix, test or documentation change, see the
[contributing guide](https://github.com/BIMSBbioinfo/PocketVina/blob/main/CONTRIBUTING.md).
If a protein is missing or a result looks wrong, let us know through the
[feedback form](https://forms.gle/e3ovm1N9jzoCRU576).

```{toctree}
:maxdepth: 2
:caption: User guide

installation
quickstart
visualisation
atlas
posebusters
output-format
gpu-sharing
hpc
migrating
faq
```

```{toctree}
:maxdepth: 2
:caption: Reference

cli
api
changelog
citing
```
