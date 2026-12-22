"""Offline smoke test: executes demo/run_demo.py and verifies exact match with expected output."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_demo_reproduces_expected(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_json = tmp_path / "demo_actual.json"
    subprocess.run(
        [sys.executable, str(repo_root / "demo/run_demo.py"), "--out-json", str(out_json)],
        check=True,
    )
    expected = json.loads((repo_root / "demo/expected_output/demo_summary.json").read_text(encoding="utf-8"))
    actual = json.loads(out_json.read_text(encoding="utf-8"))
    assert actual == expected


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_demo_reproduces_expected(Path(td))
    print("PASS: demo smoke test matched demo/expected_output/demo_summary.json exactly.")
