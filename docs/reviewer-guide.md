# starspin reviewer guide

This guide exercises the correlator and adaptive beamformer in `starspin`
without a network interface or telescope. A deterministic synthetic CODIF PCAP
fixture passes through the compiled application and HDF5 writer, and an
independent NumPy reference checks every complex visibility.

## Source and environment

```bash
git clone https://github.com/jdgsmallwood/cuda-spatial-filtering.git
cd cuda-spatial-filtering
git submodule update --init --recursive
```

The `extern/tcc` submodule pins public upstream commit
`13e143301be1059caef7a351c8edb3ff800772c5` on upstream's `master` branch. The
core Docker build uses this revision unpatched and without conda. See the
[README](../README.md#known-issue-conda-cuda-installations) for the optional
conda CUDA-header workaround.

The core environment is Linux x86-64, C++17, CUDA 12.8, CMake 3.28 or later,
cuTENSOR 2.2, HDF5, CasaCore, PSRDADA, Boost, FFTW3, and hiredis. The Dockerfile
installs these dependencies and the Python test requirements. Git submodules and
CMake FetchContent provide the remaining libraries. Internet access is needed
during image construction and initial CMake configuration. The host requires a
compatible NVIDIA driver and NVIDIA Container Toolkit.

```bash
docker build -t starspin-dev .
docker run --rm --gpus all -it -v "$PWD":/workspace starspin-dev
```

If dependency downloads stall over Docker's default bridge network on Linux,
pass `--network=host` to `docker build` and the initial configure container. The
replay and tests themselves run offline (`--network none`).

Use a Tensor-Core-capable NVIDIA GPU (FP16 Tensor Core support begins at
`sm_70`) and pass its numeric CUDA architecture (for example `89` for an RTX
4060 or `80` for an A100). The small review configuration has been verified on
an 8 GiB RTX 4060; wider multi-FPGA configurations require more GPU memory.
Optional DSPSR and PSRCHIVE tooling is not included in the container. Use a
fresh build directory for each environment.

```bash
cmake -S . -B build -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel 2 --target \
  starspin_1_8 adaptive_beam StarspinTests FineChannelizedStarspinTests \
  CUDASpatialFilteringCPUTests ProcessorTests WriterTests RunAuditTests
```

The C++ build requires CUDA for all native targets; the Python reference tests
run on CPU without CUDA:

```bash
python3 -m pip install -r requirements-test.txt
python3 -m pytest -q -ra tests
```

The GitHub Checks workflow runs formatting, linting, Python tests, DiFX
compatibility tests, and `CITATION.cff` validation; GPU tests run separately via
CTest on a CUDA host.

## GPU checks and replay

```bash
./build/tests/StarspinTests
./build/tests/FineChannelizedStarspinTests
./build/tests/CUDASpatialFilteringCPUTests
./build/tests/ProcessorTests
./build/tests/WriterTests
./build/tests/RunAuditTests
python3 tests/tools/review_starspin.py --binary build/apps/starspin_1_8 \
  --output-dir build/reviewer-replay
```

Pass a new output directory on each replay; the runner refuses to overwrite an
existing directory. It generates synthetic zero delays and empty gain/eigenvalue
inputs for single-FPGA validation, loops the 85,848-byte fixture for three
seconds, integrates four correlation blocks per output, and saves the command,
log, HDF5 file, audit sidecar, NumPy reference, and `reference/comparison.json`.

Success requires `passed: true`, relative RMS error below `1e-3`, maximum error
normalized by reference autopower below `2e-3`, and zero missing packets in each
compared integration. Because the number of completed integrations depends on
replay timing, the reference reads the actual sequence range written to HDF5. It
checks every complex output and requires conjugation and missing-scale negative
controls to fail tolerance. See [benchmarks/README.md](../benchmarks/README.md)
for throughput benchmarks.

For the full GPU regression suite, build the remaining test targets and run
`ctest --test-dir build --output-on-failure`. See
[tests/TESTING.md](../tests/TESTING.md) for the synthetic packet harness design.

### Adaptive beam replay

With the default one-FPGA, eight-channel build, run the paired-beam test from
the repository root:

```bash
ADAPTIVE_BEAM_BINARY="$PWD/build/apps/adaptive_beam" python3 -m pytest -q \
  'tests/test_adaptive_beam_app.py::test_replay_writes_paired_complex_voltages[fine-rank-one-unity]'
```

This replays synthetic packets with fine-channel decomposition and rank-one Sun
protection, then checks the resulting HDF5 files. The beam axis stores the
unfiltered voltage first and the filtered voltage second. The test verifies
finite, nonzero beam data and validates the dimensions and autocorrelations of
the recorded pre-whitening matrices.

### Two-mode spatial filtering

Build and run the GPU numerical check of the spatial filter used by
`adaptive_beam`:

```bash
cmake --build build --parallel 2 --target AdaptivePipelineTests
./build/tests/AdaptivePipelineTests --gtest_filter=AdaptivePipelineTest.UnprotectedRankTwoNullsBothModesWithUnequalReceiverPower
```

For the first 32 samples, all four receivers carry the same signal; for the next
32, only the first receiver carries a signal. These two spatial patterns give
the correlation matrix rank two with unequal receiver power. With nulling rank
two and source protection disabled, the test verifies that the real and
imaginary parts of the filtered voltage are each within `0.03` of zero for every
sample in both polarizations.

### Replay from the installed prefix

In the build container, stage the `observing` component into a fresh directory
on the host-mounted workspace:

```bash
cmake --install build --prefix /workspace/starspin-install --component observing
```

From the host, mount only that prefix in a fresh container to run the installed
synthetic replay example:

```bash
mkdir -p starspin-install-results
docker run --rm --gpus all --network none --workdir /tmp \
  -v "$PWD/starspin-install":/opt/starspin:ro \
  -v "$PWD/starspin-install-results":/results \
  starspin-dev env -u LD_LIBRARY_PATH CUDA_CACHE_DISABLE=1 \
  python3 /opt/starspin/share/starspin/examples/tests/tools/review_starspin.py \
  --binary /opt/starspin/bin/starspin_1_8 --output-dir /results/replay
```

## External verification and optional services

- **DiFX verification**: See [starspin–DiFX verification](difx-validation.md) for
  coarse-channel visibility comparison against DiFX 2.9.0's `zerocorr`.
- **Kernel UDP loopback**: See [kernel loopback](kernel-loopback.md) for a
  two-process local UDP capture check using `KernelSocketPacketCapture`.
- **Site configuration**: See [deployment configuration](deployment.md) for
  external JSON configuration, calibration gains, stream maps, and template
  files.
- **Optional live monitoring**: See [monitoring/README.md](../monitoring/README.md)
  for the localhost-only Redis/Grafana stack and synthetic dashboard checks.
