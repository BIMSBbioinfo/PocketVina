"""Offline regression checks for the Linux release workflow."""
import tempfile
import unittest
from pathlib import Path

from check_manylinux import TARGET, check
from package_linux import validate_input

WHEEL = Path("dist/pocketvina-0.5.1-py3-none-linux_x86_64.whl")


def report(**changes):
    return {"version": 1, "wheel": WHEEL.name, "pure": False, "overall_tag": TARGET, "sym_tag": TARGET,
            "pyfpe": False, "ucs2": False, "unsupported_isa": False, "external_libs": {},
            "policy_upgrades": {}, **changes}


class ManylinuxCheck(unittest.TestCase):
    def test_compatible(self):
        check(report(), WHEEL)
        older = "manylinux_2_17_x86_64"
        check(report(overall_tag=older, sym_tag=older), WHEEL)
        check(report(policy_upgrades={older: {"libs_to_eliminate": ["libexample.so"]}}), WHEEL)

    def test_symbol_match_is_insufficient(self):
        with self.assertRaises(ValueError):
            check(report(overall_tag="linux_x86_64"), WHEEL)

    def test_policy_blockers(self):
        for blocker in ({"libs_to_eliminate": ["libOpenCL.so.1"]}, {"blacklisted_symbols": {"libc.so.6": ["x"]}}):
            with self.subTest(blocker=blocker), self.assertRaises(ValueError):
                check(report(policy_upgrades={TARGET: blocker}), WHEEL)
        with self.assertRaises(ValueError):
            check(report(external_libs={"libOpenCL.so.1": None}), WHEEL)

    def test_untrusted_or_unexpected_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected = Path(tmp) / "libOpenCL.so.1"
            expected.write_bytes(b"corrupt")
            for libs in ({}, {"libOpenCL.so.1": None}, {"libOpenCL.so.1": "/another/libOpenCL.so.1"},
                         {"libOpenCL.so.1": str(expected)}, {"libOpenCL.so.1": str(expected), "other.so": "x"}):
                with self.subTest(libs=libs), self.assertRaises(ValueError):
                    validate_input(report(external_libs=libs), WHEEL, expected)

    def test_invalid_or_incompatible_report(self):
        for change in ({"overall_tag": "manylinux_2_35_x86_64"}, {"sym_tag": "manylinux_2_35_x86_64"},
                       {"overall_tag": "manylinux_2_34_aarch64"}, {"overall_tag": "musllinux_1_2_x86_64"},
                       {"unsupported_isa": True}, {"pure": True}, {"error": "failed"}, {"wheel": "other.whl"},
                       {"version": 2}, {"version": True}, {"policy_upgrades": []}, {"external_libs": None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(report(**change), WHEEL)
        for key in report():
            partial = report()
            del partial[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                check(partial, WHEEL)


if __name__ == "__main__":
    unittest.main()
