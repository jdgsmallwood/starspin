#!/usr/bin/env python3
"""Benchmark sweep for the cuda-spatial-filtering pipeline.

Runs the per-component throughput microbenchmarks built in `apps/`:

  - bench_capture   -- raw kernel-socket packet capture (recvmmsg ingestion)
  - bench_processor -- ring-buffer reassembly, 8 configs (1..32ch, 1/4fpga)
  - bench_gpu       -- four-FPGA channel and correlation-packet sweeps
  - bench_writers   -- HDF5 visibilities/eigendata writer throughput, 8 configs

and prints a summary table of packets/sec and GB/sec for each stage so the
slowest stage (the bottleneck) is obvious at a glance.

For end-to-end paired-voltage replay use adaptive_beam.py; for correlator
correctness use tests/tools/review_starspin.py. Component rates exclude the other
pipeline stages.

Example:

    python3 benchmarks/run_benchmarks.py \\
        --build-dir /workspace/build --duration 10 \\
        --interfaces eth0,eth0,eth0,eth0
"""

import argparse
import datetime
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_/]*)=([-+0-9.eE]+)")
PROCESSOR_HDR_RE = re.compile(r"\[Processor ch=(\d+) fpga=(\d+) rx=(\d+)\]")
VIS_WRITER_HDR_RE = re.compile(r"\[Vis Writer ch=(\d+) fpga=(\d+) rx=(\d+)\]")
EIGEN_WRITER_HDR_RE = re.compile(r"\[Eigen Writer ch=(\d+) fpga=(\d+) rx=(\d+)\]")
CORRBEAM_HDR_RE = re.compile(r"\[CorrBeam ch=(\d+) fpga=(\d+) rx=(\d+)\]")
LAMBDAGPU_HDR_RE = re.compile(r"\[LambdaGPU ch=(\d+) fpga=(\d+) rx=(\d+)\]")


def parse_kv_line(line: str) -> dict:
    """Parse a `key=value key2=value2 ...` summary line into a dict of floats."""
    out = {}
    for key, value in KV_RE.findall(line):
        try:
            out[key] = float(value)
        except ValueError:
            pass
    return out


def find_summary_lines(stdout: str, prefix: str) -> list:
    return [line for line in stdout.splitlines() if line.startswith(prefix)]


def run(cmd, cwd=None, env=None, timeout=None, label=None):
    print(f"\n=== {label or cmd[0]} ===")
    print(f"$ {' '.join(shlex.quote(c) for c in cmd)}")
    try:
        result = subprocess.run(
            cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        print(f"!! {label or cmd[0]} timed out after {timeout}s")
        stdout = (
            exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        )
        print(stdout)
        print(stderr, file=sys.stderr)
        raise RuntimeError(f"{label or cmd[0]} timed out after {timeout}s") from exc
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"{label or cmd[0]} exited with code {result.returncode}")
    return result.stdout


def collect_meta() -> dict:
    """Collect git commit, branch, hostname, and timestamp for the result JSON."""
    meta = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "hostname": socket.gethostname(),
        "git_commit": None,
        "git_branch": None,
    }
    try:
        meta["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        meta["git_branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass
    return meta


def _ensure_loopback_pcap(pcap_path: Path) -> bool:
    """Ensure a capture file exists at pcap_path for loopback replay.

    Prefers the repo's example_packets.pcapng (a real LAMBDA capture), then
    falls back to generating a synthetic one with create_pcap.py.
    Returns True if a file is ready, False if neither worked.
    """
    if pcap_path.exists():
        return True
    # Use the real capture file if present in the repo root
    example = REPO_ROOT / "example_packets.pcapng"
    if example.exists():
        print(f"Using {example} for loopback capture (symlinking to {pcap_path})")
        pcap_path.parent.mkdir(parents=True, exist_ok=True)
        pcap_path.symlink_to(example)
        return True
    print(f"\n=== Generating loopback PCAP at {pcap_path} ===")
    gen_cmd = [
        sys.executable,
        str(REPO_ROOT / "tests/tools" / "create_pcap.py"),
        "--number_packets",
        "500",
        "--number_channels",
        "8",
        "--number_receivers",
        "10",
        "--output",
        str(pcap_path),
    ]
    try:
        subprocess.check_call(gen_cmd)
        return True
    except subprocess.CalledProcessError as exc:
        print(
            f"!! create_pcap.py failed (exit {exc.returncode}); skipping bench_capture"
        )
        return False


def bench_capture(args, env, results):
    binary = args.build_dir / "apps" / "bench_capture"

    # On loopback (default interface "lo"), auto-generate a pcap if none supplied.
    loopback_pcap = args.capture_loopback_pcap
    if loopback_pcap is None and args.interfaces == "lo":
        loopback_pcap = Path("/tmp/bench_loopback.pcap")

    if loopback_pcap is not None and not _ensure_loopback_pcap(loopback_pcap):
        return

    cmd = [
        str(binary),
        "-i",
        args.interfaces,
        "-p",
        str(args.port),
        "--duration",
        str(args.capture_duration),
        "--recv-buffer-size",
        str(args.recv_buffer_size),
    ]

    loopback_proc = None
    if loopback_pcap is not None:
        sender = args.build_dir / "apps" / "udp_sender"
        loop_cmd = (
            f"while true; do {shlex.quote(str(sender))} "
            f"{shlex.quote(str(loopback_pcap))} "
            f"{shlex.quote(str(args.port))} 127.0.0.1 >/dev/null 2>&1; done"
        )
        loopback_proc = subprocess.Popen(["bash", "-c", loop_cmd], preexec_fn=os.setsid)
        time.sleep(0.5)

    try:
        stdout = run(
            cmd, env=env, timeout=args.capture_duration + 30, label="bench_capture"
        )
    finally:
        if loopback_proc is not None:
            os.killpg(os.getpgid(loopback_proc.pid), signal.SIGTERM)
            loopback_proc.wait()

    for line in find_summary_lines(stdout, "[Capture TOTAL]"):
        results["capture"] = parse_kv_line(line)


def bench_processor(args, env, results):
    binary = args.build_dir / "apps" / "bench_processor"
    cmd = [str(binary), "--duration", str(args.processor_duration)]
    # 8 configs each running for processor_duration
    timeout = args.processor_duration * 8 + 60
    stdout = run(cmd, env=env, timeout=timeout, label="bench_processor")

    processor_rows = []
    for line in stdout.splitlines():
        m = PROCESSOR_HDR_RE.match(line)
        if m:
            row = {
                "nr_channels": int(m.group(1)),
                "nr_fpga_sources": int(m.group(2)),
                "nr_receivers": int(m.group(3)),
            }
            row.update(parse_kv_line(line))
            processor_rows.append(row)

    if processor_rows:
        results["processor"] = processor_rows
    else:
        # Backward compatibility: single-config old format
        for line in find_summary_lines(stdout, "[Packet Processor]"):
            results["processor"] = parse_kv_line(line)


def gpu_benchmark(args, env, results):
    # Prefer bench_gpu (multi-config) over gpu_benchmark (single compile-time config).
    bench_gpu_bin = args.build_dir / "apps" / "bench_gpu"
    legacy_bin = args.build_dir / "apps" / "gpu_benchmark"

    if bench_gpu_bin.exists():
        # bench_gpu runs the 4-FPGA CorrBeamOnly channel sweep (4 configs),
        # the 4-FPGA CorrBeamOnly corr-packet sweep (5 configs), and the
        # 4-FPGA LambdaGPU full-pipeline channel sweep (4 configs)
        # sequentially; each TCC
        # NVRTC compile is cached after the first run.  Add 120 s/config for
        # first-run compile.
        n_configs = 13
        timeout = args.gpu_duration * n_configs + 120 * n_configs
        cmd = [str(bench_gpu_bin), "--duration", str(args.gpu_duration)]
        if args.gpu_num_buffers != 5:
            cmd += ["--num-buffers", str(args.gpu_num_buffers)]
        if args.gpu_with_output:
            cmd += ["--with-output"]
        stdout = run(cmd, env=env, timeout=timeout, label="bench_gpu")

        # bench_gpu prints three sweeps under "=== ... ===" section markers;
        # the corr-packet sweep reuses the same 8ch/4fpga
        # (nr_channels, nr_fpga_sources) pair as the channel sweep, so it
        # must be kept out of gpu_pipeline (which the plots key on those
        # pairs) even though it matches the same CorrBeam header regex.
        section = "channel_sweep"
        corrbeam_rows = []
        corrsweep_rows = []
        lambdagpu_rows = []
        for line in stdout.splitlines():
            if line.startswith("===") and "corr-packet sweep" in line:
                section = "corr_sweep"
                continue
            if line.startswith("===") and "LambdaGPU" in line:
                section = "lambdagpu"
                continue

            m = CORRBEAM_HDR_RE.match(line)
            if m:
                row = {
                    "nr_channels": int(m.group(1)),
                    "nr_fpga_sources": int(m.group(2)),
                    "nr_receivers": int(m.group(3)),
                }
                row.update(parse_kv_line(line))
                if section == "corr_sweep":
                    corrsweep_rows.append(row)
                else:
                    corrbeam_rows.append(row)
                continue

            m = LAMBDAGPU_HDR_RE.match(line)
            if m:
                row = {
                    "nr_channels": int(m.group(1)),
                    "nr_fpga_sources": int(m.group(2)),
                    "nr_receivers": int(m.group(3)),
                }
                row.update(parse_kv_line(line))
                lambdagpu_rows.append(row)

        if corrbeam_rows:
            results["gpu_pipeline"] = corrbeam_rows
        else:
            print("!! bench_gpu: no '[CorrBeam ch=...]' channel-sweep lines found")
        if corrsweep_rows:
            results["gpu_pipeline_corr_sweep"] = corrsweep_rows
        if lambdagpu_rows:
            results["gpu_pipeline_lambda"] = lambdagpu_rows
    else:
        # Legacy fallback: single-config gpu_benchmark
        cmd = [str(legacy_bin), "--duration", str(args.gpu_duration)]
        stdout = run(
            cmd, env=env, timeout=args.gpu_duration + 60, label="gpu_benchmark"
        )
        gpu_rows = []
        for line in stdout.splitlines():
            if line.startswith("[GPU Pipeline]"):
                row = parse_kv_line(line)
                gpu_rows.append(row)
        if gpu_rows:
            results["gpu_pipeline"] = gpu_rows[0] if len(gpu_rows) == 1 else gpu_rows
        else:
            print("!! gpu_benchmark: no '[GPU Pipeline]' summary line found")


def bench_writers(args, env, results):
    binary = args.build_dir / "apps" / "bench_writers"
    out_dir = args.writer_output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary),
        "--duration",
        str(args.writer_duration),
        "--num-blocks",
        str(args.writer_num_blocks),
        "-o",
        str(out_dir),
    ]
    # 8 configs × 2 writers each running for writer_duration
    timeout = args.writer_duration * 16 + 60
    stdout = run(cmd, env=env, timeout=timeout, label="bench_writers")

    vis_rows = []
    eigen_rows = []
    for line in stdout.splitlines():
        vm = VIS_WRITER_HDR_RE.match(line)
        em = EIGEN_WRITER_HDR_RE.match(line)
        if vm:
            row = {
                "nr_channels": int(vm.group(1)),
                "nr_fpga_sources": int(vm.group(2)),
                "nr_receivers": int(vm.group(3)),
            }
            row.update(parse_kv_line(line))
            vis_rows.append(row)
        elif em:
            row = {
                "nr_channels": int(em.group(1)),
                "nr_fpga_sources": int(em.group(2)),
                "nr_receivers": int(em.group(3)),
            }
            row.update(parse_kv_line(line))
            eigen_rows.append(row)

    if vis_rows:
        results["vis_writer"] = vis_rows
    else:
        for line in find_summary_lines(stdout, "[Visibilities Writer]"):
            results["vis_writer"] = parse_kv_line(line)

    if eigen_rows:
        results["eigen_writer"] = eigen_rows
    else:
        for line in find_summary_lines(stdout, "[Eigen Writer]"):
            results["eigen_writer"] = parse_kv_line(line)


def _config_label(row: dict) -> str:
    return f"{int(row.get('nr_channels', '?'))}ch/{int(row.get('nr_fpga_sources', '?'))}fpga"


def print_summary(results):
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    header = f"{'stage':<20}{'config':<15}{'packets|blocks/sec':>22}{'GB/sec':>15}"
    print(header)
    print("-" * len(header))

    rate_keys = ("packets/sec", "blocks/sec", "runs/sec", "packets|blocks/sec")
    gb_key_candidates = ("GB/sec", "output_GB/sec")

    rows_for_bottleneck = []

    def emit_row(name, config_label, metrics):
        rate = next((metrics[k] for k in rate_keys if k in metrics), None)
        gb = next((metrics[k] for k in gb_key_candidates if k in metrics), None)
        rate_str = f"{rate:,.2f}" if rate is not None else "n/a"
        gb_str = f"{gb:.4f}" if gb is not None else "n/a"
        print(f"{name:<20}{config_label:<15}{rate_str:>22}{gb_str:>15}")
        if gb is not None:
            rows_for_bottleneck.append((f"{name}[{config_label}]", gb))

    for name, val in results.items():
        if name == "meta" or not val:
            continue
        if isinstance(val, list):
            for row in val:
                emit_row(name, _config_label(row), row)
        else:
            emit_row(name, "—", val)

    if rows_for_bottleneck:
        bottleneck = min(rows_for_bottleneck, key=lambda r: r[1])
        print("-" * len(header))
        print(
            f"Bottleneck (lowest GB/sec): {bottleneck[0]} @ {bottleneck[1]:.4f} GB/sec"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=REPO_ROOT / "build",
        help="CMake build directory containing apps/bench_* binaries",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Default duration (seconds) for each microbenchmark stage",
    )
    parser.add_argument(
        "--cuda-home",
        default=os.environ.get("CUDA_HOME", "/usr/local/cuda"),
        help="CUDA_HOME passed to benchmark subprocesses",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write the full results dict as JSON to this path (includes git metadata)",
    )
    parser.add_argument(
        "--skip",
        nargs="*",
        default=[],
        choices=["capture", "processor", "gpu", "writers"],
        help="Stages to skip",
    )

    cap = parser.add_argument_group("bench_capture")
    cap.add_argument(
        "--interfaces",
        default="lo",
        help="Comma-separated NICs to capture on (or 'lo' for loopback self-test)",
    )
    cap.add_argument("--port", type=int, default=36001)
    cap.add_argument("--recv-buffer-size", type=int, default=64 * 1024 * 1024)
    cap.add_argument("--capture-duration", type=float, default=None)
    cap.add_argument(
        "--capture-loopback-pcap",
        type=Path,
        default=None,
        help="If set, continuously replay this pcap over 'lo' with "
        "udp_sender for the duration of bench_capture",
    )

    proc = parser.add_argument_group("bench_processor")
    proc.add_argument(
        "--processor-duration",
        type=float,
        default=None,
        help="Duration per config (binary runs 8 configs sequentially)",
    )

    gpu = parser.add_argument_group("bench_gpu / gpu_benchmark")
    gpu.add_argument("--gpu-duration", type=float, default=None)
    gpu.add_argument(
        "--gpu-num-buffers",
        type=int,
        default=5,
        help="Pipeline double-buffer count passed to bench_gpu",
    )
    gpu.add_argument(
        "--gpu-with-output",
        action="store_true",
        help="Enable D2H beam output in bench_gpu (off by default)",
    )

    wr = parser.add_argument_group("bench_writers")
    wr.add_argument(
        "--writer-duration",
        type=float,
        default=None,
        help="Duration per config per writer (binary runs 3 configs × 2 writers)",
    )
    wr.add_argument("--writer-num-blocks", type=int, default=100)
    wr.add_argument(
        "--writer-output-dir", type=Path, default=Path("/tmp/bench_writers_out")
    )

    args = parser.parse_args()
    if args.writer_num_blocks < 2:
        parser.error("--writer-num-blocks must be at least 2")

    for name in (
        "capture_duration",
        "processor_duration",
        "gpu_duration",
        "writer_duration",
    ):
        if getattr(args, name) is None:
            setattr(args, name, args.duration)

    env = os.environ.copy()
    env.setdefault("CUDA_HOME", args.cuda_home)

    results = {"meta": collect_meta()}

    stages = (
        ("capture", bench_capture, ("capture",)),
        ("processor", bench_processor, ("processor",)),
        ("gpu", gpu_benchmark, ("gpu_pipeline",)),
        ("writers", bench_writers, ("vis_writer", "eigen_writer")),
    )
    try:
        for name, benchmark, expected in stages:
            if name in args.skip:
                continue
            benchmark(args, env, results)
            for key in expected:
                if not results.get(key):
                    raise RuntimeError(f"{name}: no results found for {key}")
                rows = (
                    results[key] if isinstance(results[key], list) else [results[key]]
                )
                for row in rows:
                    if not any(
                        rate in row
                        for rate in ("packets/sec", "blocks/sec", "runs/sec")
                    ):
                        raise RuntimeError(
                            f"{name}: missing throughput metrics for {key}"
                        )
    except (RuntimeError, OSError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")

    print_summary(results)

    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2))
        print(f"\nWrote results to {args.json_out}")


if __name__ == "__main__":
    main()
