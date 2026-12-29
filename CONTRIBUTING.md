# Contributing to PocketVina

Everyone who takes part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Bugs and questions

Open an [issue](https://github.com/BIMSBbioinfo/PocketVina/issues). Questions can also go to the
[discussions](https://github.com/BIMSBbioinfo/PocketVina/discussions). For a bug, please include:

- the PocketVina version (`pocketvina --version`) and how you installed it: pip, conda, Docker or from source
- the OS and architecture, `pocketvina setup gpu` output, and driver version or macOS version
- the command or the Python code you ran
- the full log, from a run with `-v` (e.g. `pocketvina -v dock ...`), which adds debug messages and the traceback
  of an error

Remove credentials and sensitive data before posting.
Report security problems privately, as [SECURITY.md](SECURITY.md) explains, not in an issue.

## Development setup

Fork the repository on GitHub, clone your fork and start a branch from `dev`:

```bash
git clone https://github.com/<your-name>/PocketVina.git
cd PocketVina
git remote add upstream https://github.com/BIMSBbioinfo/PocketVina
git fetch upstream
git switch -c my-change upstream/dev
```

On Apple silicon, [build the Mac engine](docs/installation.md#macos-source-build) through the `make` step
on macOS 14 or later. Use a native arm64 environment for the editable install below.
The engine included in a fresh checkout targets Linux x86_64 and requires the
[OpenCL loader and GPU driver](docs/installation.md#linux-with-nvidia-or-amd).

Install PocketVina with the development tools (pytest, the pinned ruff, the notebook runner) and Meeko.

```bash
conda create -n pocketvina-dev -c conda-forge python=3.12 pip -y
conda activate pocketvina-dev
pip install -e ".[dev,meeko]"
```

The code must run on Python 3.12 through 3.14. Please ask in an issue before you add a dependency.

The engine's sources (C++ and OpenCL) are in `pocketvina/main`, `pocketvina/lib` and `pocketvina/OpenCL`.
[Building the engine](docs/installation.md#building-the-engine) shows how to compile it.

## Tests

Most tests need no GPU. They replace the docking engine with `tests/fake_engine.py`, a Python script that takes the
engine's command line and writes output files in the engine's format. CI runs them with:

```bash
python -m pytest tests -m "not gpu"
```

Tests marked `gpu` need a GPU and the real engine. Some tests exercise NVIDIA-specific scheduling.
On an Apple silicon Mac, build the native engine in the checkout first. GPU tests are opt-in.

```bash
POCKETVINA_GPU_TESTS=1 python -m pytest tests -m gpu
```

Tests marked `network` read the public PocketVina Atlas and run only with `POCKETVINA_NETWORK_TESTS=1`.

To check a packaged build, [install the wheel](docs/installation.md#test-a-build-before-release)
outside the checkout and follow the [laptop GPU example](docs/gpu-sharing.md#testing-a-laptop-gpu).

CI installs the wheel built from the source distribution on Python 3.12, 3.13 and 3.14.
It checks the installed package outside the checkout, then runs pytest from the repository root.
For local runs with the same extras and dependency pins as the [CI test job](.github/workflows/ci.yml),
use this editable install instead.

```bash
python -m pip install -c .github/constraints.txt -e ".[dev,meeko,app,docs,bust,viz]"
```

The weekly test job resolves dependencies without the constraints file. The lint job still pins Ruff.
When updating dependencies, refresh the constraints and check the Conda solve separately.

## Native wheel checks

The Linux and macOS workflows use uv-managed Python 3.12 to build each platform wheel once.
They install that wheel with pip in fresh environments for Python 3.12, 3.13 and 3.14.
With one matching wheel in `dist/`, run `bash .github/scripts/check-wheel.sh` to test it
with your current Python. Pass versions such as `3.13 3.14` to test additional interpreters
with uv. The default check and normal PocketVina installations only need pip.

## GitHub Actions dependencies

When adding or changing an action, run `gh actions-lock` from the repository root
(install once with `gh extension install github/gh-actions-lock`). Review and commit
`.github/workflows/actions.lock` with the workflow changes. Run `gh actions-lock --verify`
to check the pins. Dependabot groups weekly GitHub Actions version updates into a PR
against `dev` once the configuration reaches `main`.

## Lint

CI checks the code with ruff 0.17.8, the version the `dev` extra installs (newer versions add rules):

```bash
ruff check pocketvina/io pocketvina/*.py tests
```

## Docs

The docs are the Markdown pages in `docs/`, built with Sphinx. Build them as CI does, with warnings as errors:

```bash
pip install -c .github/constraints.txt -r docs/requirements.txt
sphinx-build -W -b html docs docs/_build/html
```

Then open `docs/_build/html/index.html`.

## Pull requests

Open pull requests against `dev`.
Add or update tests for changes in behaviour. Describe user-facing changes in
[docs/changelog.md](docs/changelog.md) under Added, Changed, Fixed or Removed in the unreleased section.
If there is no such section, add `## Not released yet` at the top.

## How we credit contributions

In the [changelog](docs/changelog.md#049), credit each contribution in the entry that describes
the change. Link the contributor's GitHub handle and pull request. If someone else diagnosed the
problem, credit them alongside the fix and link their report.

At the end of each release, thank each contributor once under **Contributors**. Use plain
`@username` mentions in GitHub release notes.

## License

By contributing, you agree that your contribution is released under the same licence as the files it changes (see
the License section of the [README](README.md#license)).
