"""GPU-free checks of the kernel2 dispatch contract."""
import shutil
import subprocess

import pytest

from pocketvina import engine, pipeline


def test_search_launch_and_kernel_indexing(repo_root, tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("needs a C++17 compiler")
    package = repo_root / "pocketvina"
    exe = tmp_path / "opencl_search"
    subprocess.run([compiler, "-std=c++17", "-DSMALL_BOX", "-I", package / "lib",
                    "-I", package / "OpenCL/inc", "-I", package / "OpenCL/src/kernels",
                    repo_root / "tests/opencl_search.cpp", "-o", exe], check=True)
    subprocess.run([exe], check=True, timeout=60)


def test_old_explicit_kernel_cache_is_cold(monkeypatch, tmp_path):
    monkeypatch.setenv("POCKETVINA_KERNEL_CACHE", str(tmp_path))
    cache = engine.kernel_cache_dir()
    for name in ("Kernel1_Opt.bin", "Kernel2_Opt.bin"):
        (tmp_path / name).write_bytes(b"old")
    assert not pipeline._has_kernels(cache)
    for name in engine.KERNEL_FILES:
        (tmp_path / name).write_bytes(b"new")
    assert pipeline._has_kernels(cache)
    assert (tmp_path / "Kernel2_Opt.bin").read_bytes() == b"old"
