
# Starspin

[![Checks](https://github.com/jdgsmallwood/cuda-spatial-filtering/actions/workflows/checks.yml/badge.svg)](https://github.com/jdgsmallwood/cuda-spatial-filtering/actions/workflows/checks.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.md)

starspin is a CUDA signal-processing package used to commission the **LAMBDA telescope**.
Its correlator produces integrated full-polarization visibilities. Its adaptive
beamformer uses short-term correlation matrices to suppress interference before
forming beams. The pulsar application supplies beam voltages or detected
intensity to a PSRDADA ring for downstream folding.

Start with the [reviewer guide](docs/reviewer-guide.md) for installation and a
small offline replay with an independent numerical check. See the
[output format](docs/starspin-output.md), [architecture](docs/architecture.md),
and [deployment configuration](docs/deployment.md) and [kernel loopback test](docs/kernel-loopback.md) for details.
The [submission checklist](docs/joss-readiness.md) records remaining release gates.
Use the [marimo viewers](scripts/README.md) to inspect visibility or complex-voltage beam HDF5 output.

## Statement of need

Commissioning a radio telescope requires tracing unexpected correlations back to
packet loss, stream mapping, delay alignment, channelization, or the instrument.
Starspin connects LAMBDA's packet formats and calibration inputs to GPU correlation,
retaining configuration and data-quality metadata alongside the visibilities.
Recorded-packet replay allows the same processing path to be checked without an
operating telescope. Starspin uses ASTRON's Tensor-Core Correlator and gpu-filter
rather than implementing replacement correlation and PFB libraries.

The source is organised by use:

| Directory | Build targets and purpose |
| --- | --- |
| [apps](apps/) | `starspin_*` for visibilities, `adaptive_beam` for paired unfiltered and filtered voltages, and `pulsar_fold*` for pulsar observing. |
| [diagnostics](diagnostics/) | `pointing_enu`, antenna spectra, delay capture and correlation, [eight-channel voltage recording](docs/starspin-output.md#eight-channel-antenna-voltage-recorder), and packet senders for network checks. |
| [research](research/) | `adaptive_beamformed_bandpass` for automatic mode selection and shrinkage, projection export and saved-projection bandpasses, and the combined `observe_*` pipeline. |
| [benchmarks](benchmarks/README.md) | Native benchmarks, capture-only variants, and Python runners for measuring individual stages and end-to-end replay. |

## Prerequisites

| Dependency | Version | Notes |
|------------|---------|-------|
| CUDA | ≥12.6 | cuSOLVER, cuFFT, cuBLAS, cuTENSOR, NVRTC required |
| cuTENSOR | ≥2.2 | Set `CUTENSOR_ROOT` for a non-standard installation |
| HDF5 | ≥1.10 | With C bindings |
| CFITSIO | ≥4.0 | |
| CasaCore | ≥3.4 | |
| PSRDADA | pinned in Dockerfile | `$PSRHOME` points at the install prefix |
| Boost, FFTW3, hiredis | distribution development packages | Required by gpu-filter and Redis output dependencies |
| CMake | ≥3.28 | FetchContent and cmake_path support |
| Python | ≥3.10 | Reference tests and offline tools; install `requirements-test.txt` |

Dependencies in `extern/` (TCC, ccglib, cudawrappers, spdlog, xtensor, argparse, HighFive,
googletest, xtl, libpcap) are git submodules — run
`git submodule update --init --recursive` if they are missing.

## Building

### In the Docker container

Build and launch the core environment (requires NVIDIA Container Toolkit):

```bash
docker build -t starspin-dev .
docker run --rm --gpus all -it -v "$PWD":/workspace starspin-dev
```

The container includes the core correlator dependencies, not DSPSR or PSRCHIVE.
Use an explicit CUDA architecture; `89` below is for an RTX 4060.
See the reviewer guide for the current clean-clone status.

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
observing binaries, their packaged runtime support, and the correlator replay fixture.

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

Each component installs its already-built variants. Executables retain their
`build/apps/` paths and install into `bin/`. The optional `delay_correlation`
library installs into `lib/` with the diagnostics component. Benchmarks and
synthetic pulsar replay targets are explicit build targets only.

For ibverbs capture, grant `cap_net_raw=ep` to each installed binary after
installing it. Reinstalling a binary removes its previous file capability.

### Eight-channel Starspin without fine channelization

Build `starspin_1_8_coarse`, `starspin_2_8_coarse`, `starspin_3_8_coarse`, or
`starspin_4_8_coarse` for the required FPGA count. For four FPGAs:

```bash
cmake -S . -B build
cmake --build build --target starspin_4_8_coarse --parallel 4
```

Run `build/apps/starspin_4_8_coarse` with the usual capture, delay, mapping and
packet-format options. These targets correlate the eight incoming FPGA channels
directly, with no fine PFB, FFT or fine-bin trimming. Delay correction, scaling,
gains and stream reordering still apply. Internally, `NR_FINE_CHANNELS=1` means
channelization is disabled; the HDF5 output has eight channels.

### LAMBDA CODIF input

Use `--packet-format codif` for CODIF, `--packet-format lambda` for the original
packets, or `auto` (the default). CODIF supports kernel capture, ordinary ibverbs
CPU-ring capture, and PCAP replay; GPUDirect still requires legacy packets.

The October 2026 LAMBDA standard uses metadata ID `0x03BB`, Group ID equal to
the source IP's third octet, Secondary ID zero, and Station ID `At`. FPGA routing
continues to use the source IP's third octet. Replicated PCAP replay updates both
the source IP and Group ID for the new layout. The original simulation capture's
metadata ID zero and placeholder IDs remain supported; other metadata IDs and
Thread IDs outside 0–511 are rejected. Station/Secondary IDs and reserved bytes
are not used for routing or validation.

Samples and scaling are unchanged: 64 time samples of 20 complex signed 8-bit ADC
values, with per-ADC scale multipliers `2^min(exponent, 8)` from header bytes 46–55
(low nibble first). Frame counters wrap after 390,625 packets per 27 seconds.
The header's sample-period field accepts both LAMBDA's documented frame count
(390,625) and the corresponding sample count (25,000,000).

## Running Tests

```bash
cd build

ctest --output-on-failure                   # after building all test targets
./tests/StarspinTests                      # run the core correlator suite
./tests/CorrBeamPipelineTests --gtest_filter='*ExactValues*'  # run gtest binary directly
```

Python checks (no GPU required):

```bash
python3 -m pip install -r requirements-test.txt
python3 -m pytest -q -ra tests
```

Tests needing the separate `lambda_commissioning` package explicitly skip when
it is absent. The Checks badge covers formatting, Python and citation checks,
not GPU tests. See [contributing](CONTRIBUTING.md#code-style) for lint and formatter commands.

## Known issue: conda CUDA installations

The core Docker environment uses the system compiler and CUDA toolkit; conda is
optional. TCC is pinned to public upstream commit
`13e143301be1059caef7a351c8edb3ff800772c5` (upstream's default branch is `master`).
It locates CUDA headers relative to the loaded `libnvrtc.so`. Conda installations
can separate those locations, causing runtime compilation to fail with missing
headers such as `cooperative_groups/memcpy_async.h`. Setting `CUDA_HOME` alone
does not change this upstream lookup.

For that layout, apply the optional patch before configuring a **fresh** build:

```bash
git -C extern/tcc apply --check ../../patches/tcc/cuda-include-production.patch
git -C extern/tcc apply ../../patches/tcc/cuda-include-production.patch
cmake -S . -B build_conda -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build_conda --parallel 2 --target starspin_1_8 StarspinTests
```

The patch supplies the CUDA include directory discovered by CMake to TCC's
runtime compiler. It is not applied in the standard Docker/reviewer build.
Preserve any existing submodule edits before applying it. The patch targets the current public TCC pin.

Conda's compiler can also resolve system dependencies against an older bundled
glibc, producing link errors such as `arc4random@GLIBC_2.36` or
`strlcpy@GLIBC_2.38`. Prefer the documented Docker environment or the system
compiler. In an existing mixed environment, these host-specific linker flags
may be needed:

```bash
CUTENSOR_ROOT=/opt/conda cmake -S . -B build_conda \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--sysroot=/ -L/usr/lib/x86_64-linux-gnu -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu"
```

## Test Suites

| Binary | Source | What it covers |
|---|---|---|
| `StarspinTests` | `test_starspin_pipeline.cu` | Coarse correlation values, channel independence, zero input, and invariants |
| `FineChannelizedStarspinTests` | `test_fine_channelized_starspin.cu` | Fine-channel correlation, delay signs, receiver mapping and compact receiver configurations |
| `CUDASpatialFilteringCPUTests` | `test_packet_formats.cpp` | Wire-format packet parsing: Ethernet/IP/UDP/Custom header extraction, short-packet handling, multi-position sample layout, FPGA-ID parsing modes |
| `ProcessorTests` | `test_processor.cu` | Ring-buffer reassembly: single-packet ingestion, buffer fill/flush, multi-FPGA placement and delay alignment, frequency-range filtering, missing-packet accounting |
| `PipelineTests` | `test_pipeline.cu` | `LambdaGPUPipeline` GPU kernels: exact-value golden checks for beam/visibility output from `Ex1`, polarization/channel/scale blanking |
| `CorrBeamPipelineTests` | `test_corr_beam_pipeline.cu` | `LambdaCorrBeamOnlyGPUPipeline`: exact-value beam and visibility checks, physical invariants (autocorrelation non-negativity, Hermitian covariance), zero-weight / zero-input edge cases, multi-channel independence, multi-packet accumulation |
| `PipelineHarnessSelfTest` | `support/test_harness_selftest.cu` | Validates the shared pipeline test harness reproduces `Ex1` exact values and passes physical invariants end-to-end through the real `ProcessorState → Pipeline → Output` seam |
| `PulsarFoldTests` | `test_pulsar_fold.cu` | `LambdaPulsarFoldPipeline`: beams are non-zero with non-zero weights, zero-weights produce zero output, tracking weights are applied |
| `WriterTests` | `test_writers.cpp` | HDF5 beam/visibility/FFT writer round-trips |

See `tests/TESTING.md` for the design principles behind the shared harness in `tests/support/`.

## Domain Notes

**TCC (Tensor Core Correlator)**
- Data points per block = 128 / NR_BITS_PER_COMPONENT (e.g. 16 time points/block for 8-bit).
- Receiver padding depends on the target. Fine-channelized Starspin supports partial
  32-receiver tiles, including the 36-receiver production configuration.
- `NR_POLARIZATIONS` must be 2; zero-pad if needed.

**ccglib**
- The second GEMM operand must be column-major for its rows/columns sections only — Batch/Complex
  sections are not column-major.

**cuTENSOR**
- Assumes column-major modes. `tensor.cpp` does `std::reverse` on modes/extents so the rest of
  the code can reason in row-major terms.

### Optional live monitoring

[Redis/Grafana monitoring](monitoring/README.md) provides sampled visibility spectra,
packet statistics, per-core CPU and server/process memory. Enable it with
`--monitor`; unavailable Redis never blocks correlation. The guide includes a
localhost-only Compose stack and a synthetic replay demonstration.
