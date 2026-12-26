# SPDX-License-Identifier: Apache-2.0
"""The Hub kernel and the PyPI name reservation have different contents."""
import json
import unittest
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.9 and 3.10 development environments
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

ROOT = Path(__file__).resolve().parents[1]


class DistributionContract(unittest.TestCase):
    @unittest.skipIf(tomllib is None, "TOML parsing needs Python 3.11+ or tomli")
    def test_root_descriptor_is_not_a_wheel_release(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        self.assertEqual(project["name"], "szl-block-kv")
        self.assertIn("Private :: Do Not Upload", project.get("classifiers", []))

    def test_documented_kernel_includes_the_implementation(self):
        config = json.loads((ROOT / ".github/hf-kernels.json").read_bytes())
        matches = [k for k in config["kernels"] if k["repo_id"] == "SZLHOLDINGS/szl-block-kv"]
        self.assertEqual(len(matches), 1)
        self.assertIn(
            {"src": "torch-ext/szl_block_kv", "name": "szl_block_kv"},
            matches[0]["packages"],
        )
        package = ROOT / "torch-ext" / "szl_block_kv"
        for filename in ("__init__.py", "_invariant.py", "_ops.py"):
            with self.subTest(filename=filename):
                self.assertTrue((package / filename).read_bytes().strip())
