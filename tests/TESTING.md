# Testing strategy and shared pipeline harness

## Overview

`tests/support/` provides shared fixtures, synthetic packet builders, pipeline
factories, and numerical assertions used across all eight `Lambda*Pipeline`
variants (`include/spatial/pipeline/*.hpp`). Adding a test for a pipeline
variant consists of constructing it through a factory, running synthetic packets
through `SyntheticPipelineRun::run(...)`, and asserting physical and
mathematical invariants on the output.

## Test physical and mathematical invariants

Pipeline tests verify physical and mathematical properties of the output data
(finiteness, diagonal polarization Hermitian symmetry, non-negative
autocorrelations, eigenvalue ordering, known-tone bin concentration, and
nulling/protection behavior) so tests remain decoupled from internal kernel
staging.

Where analytical output values can be derived directly (such as constant inputs
with unity weights in `PipelineTests` and `PipelineHarnessSelfTest`, or
synthetic CODIF visibility parity against NumPy and DiFX), exact numerical
checks complement the invariant tests.

## End-to-end execution path

`SyntheticPipelineRun<Config>` (`tests/support/pipeline_harness.hpp`) connects a
real `ProcessorState<Config>`, a real `Lambda*Pipeline<Config>`, and a real
`SingleHostMemoryOutput<Config>` along the production data path:

```
PacketInput -> ProcessorState -> GPUPipeline -> Output
```

It feeds synthetic wire-format packets through `ProcessorState`'s normal
write-pointer protocol (`get_current_write_pointer`,
`add_received_packet_metadata`, `get_next_write_pointer`), sets
`synchronous_pipeline = true` so `handle_buffer_completion()` executes the
pipeline deterministically on the calling thread, and inspects the resulting
host output arrays. (`test_pipeline.cu` additionally includes lower-level
isolated kernel tests using `DummyFinalPacketData`.)

## Components (`tests/support/`)

- **`test_configs.hpp`** — small `LambdaConfig` instantiations shared across
  pipeline tests (`SmallSingleFPGAConfig`, `SmallMultiFPGAConfig`,
  `SmallTwoChannelConfig`, `SmallTwoPacketConfig`, and fine-channelized variants).
- **`synthetic_packets.hpp`** — `build_lambda_wire_packet<Config>(...)` and
  `feed_lambda_packet<Config>(...)`, constructing Ethernet + IP + UDP +
  `CustomHeader` + payload frames parameterized by sample and scale callbacks.
- **`pipeline_harness.hpp`** — `SyntheticPipelineRun<Config>`,
  `make_unity_beam_weights<Config>()`, `make_unity_antenna_gains<Config>()`, and
  per-variant `pipeline_factories::make_*_pipeline<Config>(...)` helpers matching
  each pipeline's constructor signature.
- **`assertions.hpp`** — `assert_all_finite` and
  `assert_autocorrelation_invariants`.
- **`test_harness_selftest.cu`** — `PipelineHarnessSelfTest`, verifying the
  harness against analytical beam/visibility outputs, physical invariants,
  arrival-flag ordering, and repeated multi-buffer construction/destruction.

## Packed triangular baseline storage

TCC stores visibilities in packed lower-triangular form:
`baseline_index(i, j) = j * (j + 1) / 2 + i` for `i <= j` (see
`extern/tcc/libtcc/kernel/TCCorrelator.cu`). Because conjugate cross-baseline
pairs `(j, i)` for `j > i` are not stored separately,
`assert_autocorrelation_invariants` checks each receiver's diagonal polarization
covariance block `V[baseline(r, r)][p][q]`, verifying real, non-negative
diagonal powers and Hermitian off-diagonal entries.

## Capture, CUDA graphs, and GPU resource lifetime

`RuntimeTests` verifies CUDA graph capture, graph replay, failed-capture
cleanup, and eager fallback on the same stream, along with `ObservingRun`
startup/shutdown ordering and error handling across `ProcessorState` threads.

`PipelineHarnessSelfTest.RepeatedMultiBufferResourceLifetime` repeatedly
constructs and destroys the six `std::deque`-backed pipelines
(`LambdaGPUPipeline`, `LambdaStarspinPipeline`,
`LambdaAdaptiveBeamformedSpectraPipeline`, `LambdaBeamformedSpectraPipeline`,
`LambdaProjectionPipeline`, and `LambdaPulsarFoldPipeline`) using dimensions
that exercise their output paths.

Run GPU suites on a CUDA-capable host via `ctest --test-dir build --output-on-failure`.
Set `ADAPTIVE_PARITY_OUTPUT` to a writable HDF5 path to run the standalone
fixture-generation case in `AdaptivePipelineTests`; `AdaptiveDetectionParityPythonCheck`
generates and checks its own fixture automatically.

## Beam steering and output transfers

`SteeringSetupTests` verifies coarse/fine frequency grids, hardware and
canonical receiver ordering, tracked/untracked beams, calibration gain loading,
and immutable calibration ownership across moves.

`OutputTransferTests` holds a CUDA stream before queued copies to confirm that
`BufferedOutput` writers wait for GPU copy completion across ring wraps, that
adaptive eigenmode counts complete separately before beam publication, and that
null writers skip copies cleanly.

## Arrival-mask ownership

`LambdaGPUPipeline`, `LambdaCorrBeamOnlyGPUPipeline`, and
`LambdaAdaptiveBeamformedSpectraPipeline` reserve their beam output block and
copy arrival flags via `Output::register_beam_data_block_with_arrivals` before
ingest schedules input-buffer release. Tests in `PipelineHarnessSelfTest` and
`AdaptivePipelineTests` synchronize the GPU before returning the arrival landing
pointer so any prematurely queued buffer release would zero the flags before
copying.

`LambdaStarspinPipeline` reads sequence ranges and missing-packet counts before
ingest and reclaims host buffers via event-polled completion.

## Pinned memory initialization

`LambdaFinalPacketData` allocates pinned host memory via `cudaHostAlloc` (which
does not zero-initialize) and clears `samples`, `scales`, and `arrivals` in its
constructor so delay-alignment padding and missing slots start at zero even when
CUDA reuses pinned-memory allocations across test instances.

## Adding a test for a new pipeline variant

1. Add a factory helper in `tests/support/pipeline_harness.hpp` if needed.
2. Select or add a small `LambdaConfig` in `tests/support/test_configs.hpp`.
3. Drive the pipeline with `SyntheticPipelineRun<Config>` using `run(...)` or
   `run_uniform(...)`.
4. Assert invariants with `tests/support/assertions.hpp`, adding analytical
   exact-value checks where simple closed-form expectations exist.

## Monitoring and ephemeris prerequisites

The CPU monitor tests in `tests/test_monitor.py` require `g++`,
`libhiredis-dev`, and `nlohmann-json3-dev` (installed by `Dockerfile` and CI).
Run them in strict mode with:

```bash
SPATIAL_REQUIRE_MONITOR_TESTS=1 python3 -m pytest -q -ra tests/test_monitor.py
```

Without `SPATIAL_REQUIRE_MONITOR_TESTS=1`, missing compiler or header
prerequisites report explicit pytest skips.

For CasaCore ephemeris lookups (`PointingTests` and solar steering), ensure
`DE200` and `DE405` are reachable under `/var/lib/casacore/data/ephemerides`
(the repository `Dockerfile` symlinks them from
`/usr/share/casacore/data/ephemerides`).

## Voltage recorder checks

In a CUDA build with `BUILD_TESTING=ON`, run
`cmake --build build --target check_voltage_recorder`. This builds
`record_voltages_4_8` and `VoltageQuantizationTests`, checks exact GPU quantizer
bytes, replays four synthetic FPGA streams to HDF5 against a NumPy PFB/FFT
reference, and verifies committed data after a write stall, queue overflow, and
a failed scale write. It requires pytest, NumPy, h5py, a C compiler, and HDF5
development headers discoverable via `pkg-config`.
