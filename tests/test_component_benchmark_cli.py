"""Component-only benchmarking must not require obsolete observe settings."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


def test_component_sweep_does_not_require_observe_interfaces(tmp_path):
    runner = Path(__file__).resolve().parents[1] / "benchmarks/run_benchmarks.py"
    report = tmp_path / "results.json"
    result = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--build-dir",
            str(tmp_path / "unbuilt"),
            "--skip",
            "capture",
            "processor",
            "gpu",
            "writers",
            "--json-out",
            str(report),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert set(json.loads(report.read_text())) == {"meta"}


@pytest.mark.parametrize(
    "body, succeeds",
    [
        ("print('[Processor ch=8 fpga=1 rx=10] packets/sec=42 GB/sec=1')", True),
        ("raise SystemExit(7)", False),
        (
            "print('[Processor ch=8 fpga=1 rx=10] packets/sec=42'); raise SystemExit(7)",
            False,
        ),
        ("print('no benchmark results')", False),
        ("print('[Processor ch=8 fpga=1 rx=10]')", False),
    ],
)
def test_component_stage_reports_execution_failure(tmp_path, body, succeeds):
    runner = Path(__file__).resolve().parents[1] / "benchmarks/run_benchmarks.py"
    binary = tmp_path / "apps/bench_processor"
    binary.parent.mkdir()
    binary.write_text(f"#!{sys.executable}\n{body}\n")
    binary.chmod(0o755)
    report = tmp_path / "results.json"
    result = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--build-dir",
            str(tmp_path),
            "--skip",
            "capture",
            "gpu",
            "writers",
            "--json-out",
            str(report),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert (result.returncode == 0) == succeeds, result.stdout + result.stderr
    if succeeds:
        assert json.loads(report.read_text())["processor"][0]["packets/sec"] == 42
    else:
        assert not report.exists()


def test_component_timeout_is_failure():
    runner = Path(__file__).resolve().parents[1] / "benchmarks/run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("component_benchmarks", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(RuntimeError, match="timed out"):
        module.run([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.05)


@pytest.mark.parametrize("slots", [-1, 0, 1])
def test_writer_cli_rejects_invalid_capacity(tmp_path, slots):
    runner = Path(__file__).resolve().parents[1] / "benchmarks/run_benchmarks.py"
    result = subprocess.run(
        [sys.executable, str(runner), "--writer-num-blocks", str(slots)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "must be at least 2" in result.stderr
