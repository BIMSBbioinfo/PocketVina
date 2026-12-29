"""Repair only the freshly built Linux wheel, then verify its contents and ABI."""
import base64
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

from check_manylinux import TARGET, check
from packaging.metadata import Metadata

ENGINE = "pocketvina/PocketVina-GPU"
LICENSE = "LICENSES/ocl-icd-COPYRIGHT"
SONAME = "libOpenCL-3fc4989d.so.1.0.0"
BUNDLED = f"pocketvina.libs/{SONAME}"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def one(directory, pattern):
    match, = directory.glob(pattern)
    return match


def audit(wheel, paths, output):
    cmd = ["auditwheel", "show", "--json"]
    if paths:
        cmd.extend(["--ldpaths", paths])
    result = subprocess.check_output([*cmd, wheel])
    output.write_bytes(result)
    return json.loads(result)


def validate_input(report, wheel, loader):
    # Reject everything except the one expected external dependency, even if a generic tag would pass.
    require(report.get("wheel") == wheel.name and report.get("version") == 1, "Invalid input report")
    libs = report["external_libs"]
    require(set(libs) == {"libOpenCL.so.1"} and libs["libOpenCL.so.1"], f"Unexpected dependencies: {libs}")
    require(Path(libs["libOpenCL.so.1"]).resolve() == loader.resolve(), "Unverified OpenCL loader")
    require(hashlib.sha256(loader.read_bytes()).hexdigest() ==
            "3fc4989d3472c4c64dfe8a16642ebb07e7d5df3960db5f9247035f81d68b0a2b", "Loader digest mismatch")
    try:
        check(report, wheel)
    except ValueError:
        return
    raise ValueError("Unrepaired wheel unexpectedly passed the manylinux check")


def add_license(tree, notice):
    info = one(tree, "*.dist-info")
    metadata = info / "METADATA"
    header, body = metadata.read_bytes().split(b"\n\n", 1)
    line, = (s for s in header.splitlines() if s.startswith(b"License-Expression: "))
    expression = line.split(b": ", 1)[1]
    require(b"BSD-2-Clause" not in expression, "Review the updated upstream license expression")
    updated = (b"License-Expression: (" + expression + b") AND BSD-2-Clause\nLicense-File: " + LICENSE.encode())
    metadata.write_bytes(header.replace(line, updated) + b"\n\n" + body)
    target = info / "licenses" / LICENSE
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(notice, target)


def verify(before, after, notice, loader, work):
    # Reproduce auditwheel's SONAME edit independently. No other change to the ICD is expected.
    expected = work / "expected.so"
    shutil.copyfile(loader, expected)
    subprocess.run(["patchelf", "--set-soname", SONAME, expected], check=True)
    with zipfile.ZipFile(before) as raw, zipfile.ZipFile(after) as z:
        def files(archive):
            return {p.filename for p in archive.infolist() if not p.is_dir()}

        info, = (n.removesuffix("METADATA") for n in files(raw) if n.endswith(".dist-info/METADATA"))
        new = files(z)
        require(new == files(raw) | {BUNDLED, info + "licenses/" + LICENSE}, "Unexpected wheel inventory")
        require({f for f in new if z.read(f).startswith(b"\x7fELF")} == {ENGINE, BUNDLED}, "Unexpected ELF")
        require(z.read(BUNDLED) == expected.read_bytes(), "Unexpected bundled loader")
        require(z.read(info + "licenses/" + LICENSE) == notice.read_bytes(), "Missing ICD notice")
        meta = Metadata.from_email(z.read(info + "METADATA"), validate=True)
        require(LICENSE in meta.license_files and "BSD-2-Clause" in meta.license_expression, "License mismatch")
        require(f"Tag: py3-none-{TARGET}" in z.read(info + "WHEEL").decode().splitlines(), "Incorrect WHEEL tag")
        require(z.getinfo(ENGINE).external_attr >> 16 & 0o111, "Engine not executable")
        for f in files(raw) - {ENGINE, info + "METADATA", info + "WHEEL", info + "RECORD"}:
            require(z.read(f) == raw.read(f), f"Changed file: {f}")
        records = list(csv.reader(io.StringIO(z.read(info + "RECORD").decode())))
        require(len(records) == len(new) and {r[0] for r in records} == new, "Invalid RECORD inventory")
        for name, digest, size in records:
            if name != info + "RECORD":
                data = z.read(name)
                sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
                require(digest == "sha256=" + sha and int(size) == len(data), f"Invalid RECORD: {name}")
        print(f"Verified {len(records)} wheel entries, engine SHA256 {hashlib.sha256(z.read(ENGINE)).hexdigest()}")


def main(work):
    raw = one(work / "plain", "pocketvina-*-py3-none-linux_x86_64.whl")
    source = one(work / "plain", "pocketvina-*.tar.gz")
    with tarfile.open(source) as tar, zipfile.ZipFile(raw) as z:
        prefix = source.name.removesuffix(".tar.gz") + "/"
        require(tar.extractfile(prefix + ENGINE).read() == z.read(ENGINE) == Path(ENGINE).read_bytes(),
                "Engine changed in packaging")
        for path in [Path("pocketvina/lib/search_launch.h"), *Path("pocketvina/OpenCL/src/kernels").glob("*.cl"),
                     *Path("pocketvina/OpenCL/inc").glob("*.h")]:
            require(tar.extractfile(prefix + str(path)).read() == path.read_bytes(), f"sdist mismatch: {path}")
            if "OpenCL" in path.parts:
                require(z.read(str(path)) == path.read_bytes(), f"Wheel mismatch: {path}")
    notice = work / "icd/usr/share/doc/ocl-icd-libopencl1/copyright"
    loader = work / "icd/usr/lib/x86_64-linux-gnu/libOpenCL.so.1.0.0"
    paths = f"{loader.parent}:{work / 'syslibs'}"
    validate_input(audit(raw, paths, work / "before.json"), raw, loader)
    subprocess.run([sys.executable, "-m", "wheel", "unpack", raw, "-d", work / "unpacked"], check=True)
    tree = one(work / "unpacked", "pocketvina-*")
    add_license(tree, notice)
    subprocess.run([sys.executable, "-m", "wheel", "pack", tree, "-d", work / "licensed"], check=True)
    licensed = work / "licensed" / raw.name
    validate_input(audit(licensed, paths, work / "licensed.json"), licensed, loader)
    subprocess.run(["auditwheel", "repair", "--ldpaths", paths, "--plat", TARGET, "--only-plat",
                    "-w", "dist", licensed], check=True)
    fixed = one(Path("dist"), f"pocketvina-*-py3-none-{TARGET}.whl")
    for search, name in [(None, "final"), (str(work / "syslibs"), "without-system-icd")]:
        report = audit(fixed, search, work / f"{name}.json")
        check(report, fixed)
        require(not report["external_libs"], "Unexpected external dependencies")
    verify(raw, fixed, notice, loader, work)
    shutil.copyfile(source, Path("dist") / source.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
