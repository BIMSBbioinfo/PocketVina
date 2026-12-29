# Installation

## Install with pip

```bash
pip install pocketvina
```

Starting with **0.5.0**, pip selects the wheel for your operating system and CPU. PocketVina selects an OpenCL
GPU when it runs. For an unreleased build, [install the local wheel](#test-a-build-before-release).

| System | GPU | Hardware checks |
| --- | --- | --- |
| Linux x86_64 | NVIDIA | Tested on Tesla P40 |
| macOS 14 or later, arm64 | Apple silicon | Local source build tested on a MacBook M3 |
| Linux x86_64 | AMD | Experimental. Tested on Radeon 780M with Mesa Rusticl 26.3.3 |

Use Python 3.12–3.14. Pip installs pandas 3.1.2 or later, PyArrow 23 or later and
Open Babel via `openbabel-wheel`. Avoid installing the separate `openbabel` distribution
in the same environment because both packages provide the same Python module.

On these systems, pip installs Java 21 through [jdk4py](https://pypi.org/project/jdk4py/).
PocketVina downloads P2Rank to the user cache on first use.

The optional spellings `pip install "pocketvina[mac]"`, `pip install "pocketvina[nvidia]"` and
`pip install "pocketvina[amd]"` all install the same package on a given system. Leave the brackets out for
normal use. Use the [runtime setting](#select-a-gpu-vendor) to choose a GPU vendor.

## Requirements

### Linux with NVIDIA or AMD

Use Ubuntu 22.04, Debian 12, RHEL 9 or a newer x86_64 system with the GPU vendor's OpenCL driver.
The Linux release wheel includes the OpenCL loader. For a source checkout, install
`libOpenCL.so.1` (Debian and Ubuntu package `ocl-icd-libopencl1`). The CUDA toolkit is optional.

On NVIDIA, `nvidia-smi` shows the GPUs and driver. On either platform, `clinfo -l` should list a GPU under
the vendor's OpenCL platform. If the driver is missing, install the OpenCL runtime for your GPU model and OS.
On older Linux distributions, use the [conda packages](#conda-packages) or [build the engine](#building-the-engine).

### MacBook and other Apple silicon Macs

Use a native arm64 Python on macOS 14 or later. Check your interpreter with
`python -c "import platform; print(platform.machine())"`. If it reports `x86_64`, switch to an arm64 Python
outside Rosetta. The wheel links Apple's OpenCL 1.2 framework and includes Boost in the engine.
Intel Macs are outside the current wheel target.

## Select a GPU vendor

Leave `POCKETVINA_GPU_VENDOR` unset for automatic selection. On Linux, PocketVina looks for an NVIDIA GPU
first, then an AMD GPU. On Apple silicon it uses the Apple GPU.

To test a specific vendor, set `POCKETVINA_GPU_VENDOR` to `nvidia`, `amd` or `apple` for that command.
For a single command, use `pocketvina setup gpu --gpu-vendor amd` to check the AMD driver, then
pass `--gpu-vendor amd` to `pocketvina dock`. The equivalent settings are `gpu_vendor = "amd"` in
a TOML configuration and `PocketVinaConfig(..., gpu_vendor="amd")` in Python.

The command-line option overrides the TOML setting, which overrides the environment.
Use `auto` to restore automatic selection for one run. AMD support is experimental. The engine uses
the first matching GPU on the selected platform. Leave the NVIDIA-specific `--gpus` option unset for AMD.

On vendor-neutral OpenCL platforms such as Mesa Rusticl, only an explicit AMD preference
enables lookup by device vendor ID. Automatic selection is unchanged.

On a Radeon 780M with Mesa Rusticl 26.3.3 we tested docking with
`RUSTICL_ENABLE=radeonsi` and `POCKETVINA_GPU_VENDOR=amd`. If `clinfo -l` lists the platform
but no GPU, try setting `RUSTICL_ENABLE=radeonsi` for both the check and the docking command.
A successful `setup gpu` check confirms that the engine can open the device and create a queue.

AMD runs split large requests into batches of up to 4,096 searches, keeping the requested
search count and seed. The default kernel cache updates automatically. If you have set
`POCKETVINA_KERNEL_CACHE` explicitly, point it to a new directory when upgrading to avoid
reusing older kernels.

## Check the installation

```bash
pocketvina --version
pocketvina setup gpu
```

The GPU check asks the installed engine to find the OpenCL platform and device and create a command queue.
For a first docking run and a speed measurement, see [Testing a laptop GPU](gpu-sharing.md#testing-a-laptop-gpu).
The first run also compiles the GPU kernels.

To download P2Rank ahead of time and check which Java it uses, run `pocketvina setup p2rank`.
To inspect an existing installation without downloading, run `pocketvina setup p2rank --check`.

## Test a build before release

Open [macOS wheel](https://github.com/BIMSBbioinfo/PocketVina/actions/workflows/wheel-macos.yml) or
[Ubuntu wheel](https://github.com/BIMSBbioinfo/PocketVina/actions/workflows/wheel-ubuntu.yml).
Choose a successful run for the commit you want, download the corresponding `python-dist-macos` or
`python-dist-linux` artifact and unzip it. From that folder, install the local wheel.
For example, the Apple silicon build of 0.5.0 uses this command.

```bash
pip install ./pocketvina-0.5.0-py3-none-macosx_14_0_arm64.whl
```

For a different version or Linux, use the exact wheel filename.
Run the checks outside a source checkout so the interpreter loads the installed package.

## Google Colab

Open the
[Colab notebook](https://colab.research.google.com/github/BIMSBbioinfo/PocketVina/blob/main/notebooks/quickstart_colab.ipynb).
Choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. The first cell installs Java, OpenCL,
PocketVina and P2Rank. After a runtime restart, it skips the steps that are done.

## Docker

The Linux NVIDIA image holds PocketVina, Java, OpenCL, P2Rank and the web UI. The host needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

Build the image in the folder of the repository:

```bash
cd PocketVina
docker build --network=host -t pocketvina .
```

Check that it runs. This prints the help of `pocketvina`:

```bash
docker run --gpus all --rm pocketvina pocketvina --help
```

Dock the examples of the checkout. The results are written into the current folder:

```bash
docker run --gpus all --rm -v "$PWD:/work" -w /work pocketvina \
    pocketvina dock --proteins example/proteins --ligands example/ligands.txt --out results --top-pockets 2
```

Start the web UI on port 7860 (see `app/README.md`):

```bash
docker run --gpus all -it -p 7860:7860 pocketvina python3 app/app.py
```

## Optional Python packages

You can combine extras, for example `pip install "pocketvina[app,meeko]"`.
Use `meeko` for ligand preparation with Meeko, `app` for the web UI in `app/`, `dev` for tests and `docs` for these pages.

## conda packages

These packages target Linux x86_64. There is no conda channel with PocketVina yet. Build the packages from `recipe/` with
[rattler-build](https://github.com/prefix-dev/rattler-build) and install them from the local folder:

```bash
conda create -n build-tools -c conda-forge rattler-build
conda activate build-tools
cd PocketVina
rattler-build build --recipe recipe/ --output-dir "$HOME/pocketvina-conda"
conda create -n pocketvina -c "$HOME/pocketvina-conda" -c conda-forge pocketvina ocl-icd-system
conda activate pocketvina
```

- The engine is built with conda-forge's libraries, so it also runs on older systems.
- The conda packages need Python 3.12 or later and use conda-forge’s Open Babel.
- Do not run `pip install .` in this environment. It would replace the conda packages.
- Start Python outside the `PocketVina` folder. Inside it, `import pocketvina` loads the checkout, not the package.
- pixi skips a setup step of `ocl-icd-system`. There, set `OCL_ICD_VENDORS=/etc/OpenCL/vendors`.

`recipe/README.md` has the details.

## From source

```bash
git clone https://github.com/BIMSBbioinfo/PocketVina
cd PocketVina
```

The checkout includes a Linux x86_64 engine. On Linux, run `pip install .`.
On macOS, use the [native wheel](#test-a-build-before-release) for testing or
build a Mac engine before installing from source. When upgrading from PocketVina 0.1, run
`pip uninstall pocketvina-gpu` first. See [Migrating from PocketVina 0.1](migrating.md).

## Building the engine

This section is for developers changing the C++ engine. Wheel users can skip it.

### macOS source build

With the Xcode command line tools and Homebrew installed, run the following in a fresh checkout.

```bash
brew install boost
make -C pocketvina BOOST_ROOT="$(brew --prefix boost)" STATIC_BOOST=1
pip install .
```

For the exact Boost version and deployment target used in release wheels, see the
[macOS workflow](https://github.com/BIMSBbioinfo/PocketVina/blob/main/.github/workflows/wheel-macos.yml).

### Linux source build

Here is a build with the compiler, Boost and OpenCL from conda-forge.

```bash
conda create -n pocketvina-src -c conda-forge python=3.12 cxx-compiler make libboost-devel \
    ocl-icd ocl-icd-system opencl-headers "openjdk>=17,<26"
conda activate pocketvina-src
make -C pocketvina BOOST_ROOT="$CONDA_PREFIX" OPENCL_ROOT="$CONDA_PREFIX"
pip install .
```

- The Makefile also reads `PREFIX`, `CXX`, `CXXFLAGS` and `LDFLAGS`. `make -C pocketvina print` shows its settings.
- `make -C pocketvina install PREFIX=<prefix>` installs the engine as `<prefix>/bin/pocketvina-engine`.

PocketVina looks for the engine in this order:

1. `$POCKETVINA_ENGINE`, a path or a command name
2. the binary in the package, `pocketvina/PocketVina-GPU`
3. `pocketvina-engine` on `PATH` or next to the Python interpreter

## Troubleshooting

### The engine finds no GPU

On a Mac, check the [Python architecture and OS version](#macbook-and-other-apple-silicon-macs).
If you see an executable format error, check that you installed the arm64 wheel and that `POCKETVINA_ENGINE`
does not point at a Linux binary.

On Linux, `CL_PLATFORM_NOT_FOUND_KHR` means the loader found no OpenCL platform. Check the following.

- `OCL_ICD_VENDORS` is set. Run `unset OCL_ICD_VENDORS` and remove the line from `~/.bashrc`.
- `clinfo -l` lists no GPU. Check the vendor ICD in `/etc/OpenCL/vendors` and the matching driver installation.
- conda's OpenCL loader `ocl-icd` is installed without `ocl-icd-system`. Install `ocl-icd-system`.
- In Docker, the container was started without `--gpus all` or without the NVIDIA Container Toolkit.

### GLIBC_2.34 not found

The message `version 'GLIBC_2.34' not found`, or `GLIBCXX_3.4.29`, means that your system is older than the
prebuilt engine needs. Use the [conda packages](#conda-packages) or [build the engine](#building-the-engine).

### P2Rank does not start

P2Rank needs Java 17 to 25. PocketVina checks `JAVA_HOME` first, then the Java runtime from `jdk4py`,
then `java` on `PATH`. If an old `JAVA_HOME` overrides the packaged runtime, run `unset JAVA_HOME` for this session.
If you need to supply Java yourself, use `conda install -c conda-forge "openjdk>=17,<26"`, or load a Java module.
A newer Java stops P2Rank with `Unsupported class file major version`.
`pocketvina setup p2rank --check` shows which Java a run uses.

### No internet on the compute nodes

Run `pocketvina setup p2rank` once on a login node. See [HPC and SLURM](hpc.md).

See the [FAQ](faq.md) for more answers.
