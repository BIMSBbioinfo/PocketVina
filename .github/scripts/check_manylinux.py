"""Check the full auditwheel JSON report before applying the Linux release tag."""
import json
import re
import sys
from pathlib import Path

TARGET_MINOR = 34
TARGET = f"manylinux_2_{TARGET_MINOR}_x86_64"


def check(report, wheel):
    if not isinstance(report, dict) or type(report.get("version")) is not int or report["version"] != 1:
        raise ValueError("Unsupported auditwheel JSON schema")
    if report.get("wheel") != wheel.name or report.get("pure") is not False:
        raise ValueError("Expected the audit of this Linux binary wheel")
    if "error" in report or any(report.get(k) is not False for k in ("pyfpe", "ucs2", "unsupported_isa")):
        raise ValueError("Failed or incomplete ABI checks")

    # policy_upgrades is sparse. A compatible wheel normally has no entry for TARGET.
    upgrades = report.get("policy_upgrades")
    external = report.get("external_libs")
    if not isinstance(upgrades, dict) or not isinstance(external, dict):
        raise ValueError("Missing or invalid dependency report")
    blockers = upgrades.get(TARGET, {})
    if not isinstance(blockers, dict) or blockers:
        raise ValueError(f"{TARGET} has unresolved requirements: {blockers!r}")
    if "libOpenCL.so.1" in external:
        raise ValueError("External libOpenCL.so.1 is outside the target policy")

    # A lower glibc floor also works on 2.34. Never use sym_tag alone.
    for field in ("overall_tag", "sym_tag"):
        tag = report.get(field)
        match = re.fullmatch(r"manylinux_2_([1-9][0-9]*)_x86_64", tag) if isinstance(tag, str) else None
        if not match or not 5 <= int(match[1]) <= TARGET_MINOR:
            raise ValueError(f"Incompatible {field}={tag!r} for {TARGET}")


if __name__ == "__main__":
    try:
        check(json.load(sys.stdin), Path(sys.argv[1]))
    except ValueError as exc:
        sys.exit(f"Linux wheel rejected: {exc}")
    print(TARGET)
