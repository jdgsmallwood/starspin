# starspin

[![Checks](https://github.com/jdgsmallwood/starspin/actions/workflows/checks.yml/badge.svg)](https://github.com/jdgsmallwood/starspin/actions/workflows/checks.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.md)

starspin is a CUDA signal-processing package used to commission the **LAMBDA
telescope**. Its correlator produces integrated full-polarization visibilities.
The correlator can also stream integrations to a [GPU PSRDADA visibility ring](docs/starspin-output.md#psrdada-visibility-output).
Its adaptive beamformer uses short-term correlation matrices to suppress
interference before forming beams. The pulsar application supplies beam voltages
or detected intensity to a PSRDADA ring for downstream folding.

Start with the [reviewer guide](docs/reviewer-guide.md) for installation and an
offline replay with an independent numerical check. See the
[output format](docs/starspin-output.md), [architecture](docs/architecture.md),
[deployment configuration](docs/deployment.md), and
[kernel loopback test](docs/kernel-loopback.md) for details. Use the
[marimo viewers](scripts/README.md) to inspect visibility or complex-voltage
beam HDF5 output.

## Statement of need

Commissioning a radio telescope requires tracing unexpected correlations back to
packet loss, stream mapping, delay alignment, channelization, or the instrument.
starspin connects LAMBDA's packet formats and calibration inputs to GPU
correlation, retaining configuration and data-quality metadata alongside the
visibilities. Recorded-packet replay allows the same processing path to be
checked without an operating telescope. starspin builds on ASTRON's Tensor-Core
Correlator (TCC) and `gpu-filter` for correlation and polyphase filtering.

The source is organised by use:

| Directory | Build targets and purpose |
| --- | --- |
| [apps](apps/) | `starspin_*` for visibilities, `adaptive_beam` for paired unfiltered and filtered voltages, and `pulsar_fold*` for pulsar observing. |
| [diagnostics](diagnostics/) | `pointing_enu`, antenna spectra, delay capture and correlation, [eight-channel voltage recording](docs/starspin-output.md#eight-channel-antenna-voltage-recorder), and UDP packet replay. |
| [research](research/) | `adaptive_beamformed_bandpass` for automatic mode selection and shrinkage, projection export and saved-projection bandpasses, and the combined `observe_*` pipeline. |
| [benchmarks](benchmarks/README.md) | Native benchmarks, capture-only variants, and Python runners for measuring individual stages and end-to-end replay. |

## Prerequisites

| Dependency | Version | Notes |
| --- | --- | --- |
| CUDA | ≥12.6 | cuSOLVER, cuFFT, cuBLAS, cuTENSOR, NVRTC required |
| cuTENSOR | ≥2.2 | Set `CUTENSOR_ROOT` for a non-standard installation |
| HDF5 | ≥1.10 | With C bindings |
| CasaCore | ≥3.4 | `measures`, `tables`, `scimath`, `scimath_f`, `casa`; set `CASACORE_ROOT` if non-standard |
| PSRDADA | pinned in Dockerfile | `$PSRHOME` points at the install prefix |
| Boost, FFTW3, hiredis | distribution development packages | Required by `gpu-filter` and Redis output dependencies |
| CMake | ≥3.28 | FetchContent and `cmake_path` support |
| Python | ≥3.10 | Reference tests and offline tools; install `requirements-test.txt` |

Dependencies in `extern/` (TCC, ccglib, cudawrappers, spdlog, xtensor, argparse,
HighFive, googletest, xtl, libpcap) are git submodules — run
`git submodule update --init --recursive` if they are missing.

## Building

### In the Docker container

Build and launch the core environment (requires NVIDIA Container Toolkit):

```bash
docker build -t starspin-dev .
docker run --rm --gpus all -it -v "$PWD":/workspace starspin-dev
```

The container includes the core correlator dependencies; optional DSPSR and
PSRCHIVE tooling is not included. Pass an explicit numeric CUDA architecture
(`89` below is for an RTX 4060):

```bash
mkdir -p build

cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --target starspin_1_8 StarspinTests --parallel 2
```

### On OzStar

```bash
module load cuda/12.6.0 gcc/13.3.0 cmake/3.29.3
mkdir -p build
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=80  # A100 example
cmake --build build -- -j$(nproc)
```

### Apptainer

The Apptainer definition converts the core Docker image so both runtimes use
the same dependencies. Build it on a machine with Docker daemon access, then
copy the SIF to the GPU host:

```bash
docker build -t starspin-dev .
apptainer build starspin.sif apptainer.def
apptainer exec --nv --bind "$PWD":/workspace starspin.sif \
  bash -lc 'cd /workspace && cmake -S . -B build_apptainer -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89'
```

Use a separate build directory for each runtime. This follows Apptainer's
[Docker-daemon bootstrap workflow](https://apptainer.org/docs/user/latest/appendix.html#docker-daemon-bootstrap-agent).

### Installing binaries

Build the observing targets you need, then install them into a fresh prefix.
The `observing` component includes built correlator, adaptive beam, and pulsar
observing binaries, their packaged runtime support, and the correlator replay
fixture.

```bash
export STARSPIN_DIR=/path/to/starspin
cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$STARSPIN_DIR"
cmake --build build --parallel 2 --target starspin_1_8 adaptive_beam pulsar_fold_intensity_4_40
cmake --install build --component observing --prefix "$STARSPIN_DIR"
```

Diagnostics and research programs are built by target name. To add selected
tools to the same prefix, install their component after building them:

```bash
cmake --build build --parallel 2 --target pointing_enu adaptive_beamformed_bandpass
cmake --install build --component diagnostics --prefix "$STARSPIN_DIR"
cmake --install build --component research --prefix "$STARSPIN_DIR"
```

Each component installs its already-built variants. Executables keep their
`build/apps/` paths and install into `bin/`. The optional `delay_correlation`
library installs into `lib/` with the diagnostics component. Benchmarks and
synthetic pulsar replay targets are build-only targets.

For `libibverbs` capture, grant `cap_net_raw=ep` to each installed binary after
installing it. Reinstalling a binary removes its previous file capability.

### Eight-channel starspin without fine channelization

Build `starspin_1_8_coarse`, `starspin_2_8_coarse`, `starspin_3_8_coarse`, or
`starspin_4_8_coarse` for the required FPGA count. For four FPGAs:

```bash
cmake -S . -B build
cmake --build build --target starspin_4_8_coarse --parallel 4
```

Run `build/apps/starspin_4_8_coarse` with the usual capture, delay, mapping, and
packet-format options. These targets correlate the eight incoming FPGA channels
directly without fine PFB channelization or fine-bin trimming. Delay correction,
scaling, gains, and stream reordering still apply. Internally,
`NR_FINE_CHANNELS=1` disables channelization and produces eight output channels.

### LAMBDA CODIF input

Use `--packet-format codif` for CODIF, `--packet-format lambda` for the legacy
LAMBDA packet format, or `auto` (the default). CODIF supports kernel socket
capture, `libibverbs` CPU-ring capture, and PCAP replay.

The October 2026 LAMBDA CODIF layout uses metadata ID `0x03BB`, Group ID equal
to the source IP's third octet, Secondary ID zero, and Station ID `At`. FPGA
routing uses the source IP's third octet. Replicated PCAP replay updates both
the source IP and Group ID for the `0x03BB` layout. Metadata ID zero (emitted by
the firmware simulator) is also accepted; other metadata IDs and Thread IDs
outside 0–511 are rejected. Station/Secondary IDs and reserved bytes are ignored
during routing and validation.

Each packet carries 64 time samples of 20 complex signed 8-bit ADC values, with
per-ADC scale multipliers `2^min(exponent, 8)` packed in header bytes 46–55 (low
nibble first). Frame counters wrap after 390,625 packets per 27 seconds. The
header's sample-period field accepts both LAMBDA's documented frame count
(390,625) and the corresponding sample count (25,000,000).

## Running Tests

```bash
cd build

ctest --output-on-failure                   # after building all test targets
./tests/StarspinTests                       # run the core correlator suite
./tests/CorrBeamPipelineTests --gtest_filter='*ExactValues*'  # run a single gtest suite
```

Python checks (no GPU required):

```bash
python3 -m pip install -r requirements-test.txt
python3 -m pytest -q -ra tests
```

The Checks badge covers formatting, Python tests, and citation metadata; GPU
tests require an NVIDIA GPU and run via CTest. See
[contributing](CONTRIBUTING.md#code-style) for lint and formatter commands.

## Known issue: conda CUDA installations

The core Docker environment uses the system compiler and CUDA toolkit; conda is
optional. TCC is pinned to public upstream commit
`13e143301be1059caef7a351c8edb3ff800772c5` (upstream's default branch is
`master`). It locates CUDA headers relative to the loaded `libnvrtc.so`. Conda
installations can separate those locations, causing runtime compilation to fail
with missing headers such as `cooperative_groups/memcpy_async.h`. Setting
`CUDA_HOME` alone does not change this upstream lookup.

For that layout, apply the optional patch before configuring a **fresh** build:

```bash
git -C extern/tcc apply --check ../../patches/tcc/cuda-include-production.patch
git -C extern/tcc apply ../../patches/tcc/cuda-include-production.patch
cmake -S . -B build_conda -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build_conda --parallel 2 --target starspin_1_8 StarspinTests
```

The patch supplies the CUDA include directory discovered by CMake to TCC's
runtime compiler. It is not needed in the standard Docker build. Preserve any
existing submodule edits before applying it.

Conda's compiler can also resolve system dependencies against an older bundled
glibc, producing link errors such as `arc4random@GLIBC_2.36` or
`strlcpy@GLIBC_2.38`. Prefer the documented Docker environment or the system
compiler. In an existing mixed environment, these host-specific linker flags may
be needed:

```bash
CUTENSOR_ROOT=/opt/conda cmake -S . -B build_conda \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--sysroot=/ -L/usr/lib/x86_64-linux-gnu -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu"
```

## Core Test Suites

The repository builds C++/CUDA test suites covering packet ingest, pipelines,
channelization, adaptive filtering, and writers. Key suites include:

| Binary | Source | What it covers |
| --- | --- | --- |
| `StarspinTests` | `test_starspin_pipeline.cu` | Coarse correlation values, channel independence, zero input, and invariants |
| `FineChannelizedStarspinTests` | `test_fine_channelized_starspin.cu` | Fine-channel correlation, delay signs, receiver mapping, and compact receiver configurations |
| `AdaptivePipelineTests` | `test_adaptive_pipeline.cu` | Spatial nulling, eigenvalue shrinkage, source protection, diagonal whitening, and HDF5 beam output |
| `CUDASpatialFilteringCPUTests` | `test_packet_formats.cpp`, `test_stream_antenna_map.cpp`, `test_codif.cpp` | Wire-format LAMBDA/CODIF parsing, stream-antenna mapping, and FPGA-ID modes |
| `ProcessorTests` | `test_processor.cu`, `test_codif_ingest.cu` | Ring-buffer reassembly, multi-FPGA delay alignment, frequency-range filtering, and missing-packet accounting |
| `PipelineTests` | `test_pipeline.cu` | `LambdaGPUPipeline` GPU kernels, exact-value checks, and polarization/channel/scale blanking |
| `CorrBeamPipelineTests` | `test_corr_beam_pipeline.cu` | `LambdaCorrBeamOnlyGPUPipeline` beam and visibility checks and physical invariants |
| `PipelineHarnessSelfTest` | `support/test_harness_selftest.cu` | End-to-end validation of the shared `ProcessorState -> Pipeline -> Output` test harness |
| `PulsarFoldTests` | `test_pulsar_fold.cu` | `LambdaPulsarFoldPipeline` beam weights, tracking refreshes, and zero-weight invariants |
| `WriterTests` | `test_writers.cpp` | HDF5 beam, visibility, FFT, and eigenmode writer round-trips |

See [tests/TESTING.md](tests/TESTING.md) for the design of the shared harness in
`tests/support/`.

## Domain Notes

**TCC (Tensor-Core Correlator)**
- Data points per block = `128 / NR_BITS_PER_COMPONENT` (16 time points/block
  for 8-bit samples, 8 for fp16).
- Receiver padding depends on the target. Fine-channelized `starspin` supports
  partial 32-receiver tiles, including the 36-receiver configuration.
- `NR_POLARIZATIONS` must be 2; zero-pad if needed.

**ccglib**
- The second GEMM operand must be column-major in its row/column dimensions
  only; the batch and complex dimensions remain row-major.

**cuTENSOR**
- cuTENSOR assumes column-major modes; `src/tensor.cpp` reverses modes and
  extents so calling code works in row-major order.

**gpu-filter**
- `gpu-filter`'s FIR kernel looks forward across ticks `[T, T + NR_TAPS - 1]`.
  The extra `NR_TAPS - 1` samples reserved by `Filter::InputType` are trailing
  look-ahead zero-padding at the end of each block, not leading history.
- `gpu-filter` requires a numeric `CMAKE_CUDA_ARCHITECTURES` ≥ 70 (for example
  `89` or `80`) because cuFFTDx validates the architecture numerically at
  configure time.

### Optional live monitoring

[Redis/Grafana monitoring](monitoring/README.md) provides sampled visibility
spectra, packet statistics, per-core CPU, and server/process memory. Enable it
with `--monitor`; an unavailable Redis server never blocks correlation. The
guide includes a localhost-only Compose stack and a synthetic replay
demonstration.
