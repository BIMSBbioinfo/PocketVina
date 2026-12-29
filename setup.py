"""Build hook of the pocketvina wheel (its tag); the project metadata is in pyproject.toml.

This hook only tags the wheel. The engine is built before packaging (see pocketvina/Makefile).
Pip resolves the dependencies in pyproject.toml. P2Rank is downloaded on first use.

One wheel serves all supported Python versions on its platform. The engine is ELF on Linux, a thin arm64 Mach-O
on macOS. Without a binary, the wheel is pure Python and needs an external engine for docking.
"""
import os
import sysconfig

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pocketvina", "PocketVina-GPU")
ELF_MACHINES = {62: "x86_64", 183: "aarch64"}  # ELF e_machine -> wheel platform architecture


def _macos_platform(binary, commands: int) -> str:
    """Read the deployment target from the arm64 executable's LC_BUILD_VERSION command."""
    for _ in range(commands):
        header = binary.read(8)
        size = int.from_bytes(header[4:], "little")
        if size < 8:
            break
        if int.from_bytes(header[:4], "little") == 0x32 and size >= 24:
            platform = int.from_bytes(binary.read(4), "little")
            major = int.from_bytes(binary.read(4), "little") >> 16
            if platform == 1 and major >= 11:  # PLATFORM_MACOS
                return f"macosx_{major}_0_arm64"
            break
        binary.seek(size - 8, 1)
    raise ValueError("Missing macOS deployment target in the arm64 engine")


def engine_platform(path: str) -> str:
    """Use the engine architecture even when the build interpreter is universal2."""
    with open(path, "rb") as f:
        head = f.read(32)
        if head[:8] == b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01":  # MH_MAGIC_64, CPU_TYPE_ARM64
            return _macos_platform(f, int.from_bytes(head[16:20], "little"))
    if len(head) >= 20 and head[:4] == b"\x7fELF":
        if sysconfig.get_platform().startswith("macosx"):
            raise ValueError("This checkout contains a Linux engine. Install the macOS wheel or build the "
                             "native engine first (docs/installation.md).")
        arch = ELF_MACHINES.get(int.from_bytes(head[18:20], "little" if head[5] == 1 else "big"))
        if arch:
            return f"linux_{arch}"
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


class BdistWheel(bdist_wheel):
    """Tag ``py3-none-<platform of the engine binary>`` (``--plat-name`` overrides it), or ``py3-none-any`` without
    the binary. The files stay at the wheel's root (installed into purelib): only the tag changes."""

    def get_tag(self):
        if not os.path.isfile(ENGINE):
            return "py3", "none", "any"
        plat = super().get_tag()[2] if self.plat_name_supplied else engine_platform(ENGINE)
        return "py3", "none", plat


setup(cmdclass={"bdist_wheel": BdistWheel})
