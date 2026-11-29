# Benchmarks

Native benchmark sources live in `native/` and are defined in
`benchmarks/targets.cmake` to share application build flags. Built executables
are written to `build/apps/` and are excluded from `cmake --install`.

Use the [reviewer environment](../docs/reviewer-guide.md) with an explicit
numeric CUDA architecture. For example, on an RTX 4060 (`sm_89`):

```bash
cmake --build build --parallel 2 --target bench_weights_pipeline_40 bench_adaptive_beam_4_40
python3 benchmarks/adaptive_graphs.py \
  build/apps/bench_weights_pipeline_40 build/graph-results \
  --modes coarse fine --buffers 1 --protection off rank-one \
  --blocks 32 --repeats 1 --dry-run
```

Inspect the planned cases, then remove `--dry-run` to execute into a fresh
result folder. `adaptive_graphs.py` interleaves eager and CUDA-graph trials,
records configuration and logs, checks captured-graph counts and byte/time
accounting, and exits nonzero if any case fails. This GPU-only benchmark
excludes packet parsing and output writing.

`adaptive_beam.py` runs synthetic full-application comparisons including paired
complex-voltage writing. `run_benchmarks.py` runs component benchmarks
(`bench_capture`, `bench_processor`, `bench_gpu`, `bench_writers`). Pass
`--help` to inspect options and build the required targets first. Native
`starspin` pipeline, H2D, `libibverbs`, and visibility-writer benchmarks
(`bench_starspin_*`, `starspin_4_*_capture_only`) are also defined in
`benchmarks/targets.cmake`.

For reproducible performance measurements:

- Run one GPU workload at a time and record source/dependency revisions, build
  options, GPU/driver/CUDA versions, dimensions, buffer counts, and calibration
  or protection modes.
- Run repeated interleaved trials with identical settings, keeping failed or
  out-of-memory configurations visible.
- Separate startup, NVRTC JIT compilation, graph instantiation, and warmup from
  steady-state timing; summed GPU kernel durations differ from wall time when
  work overlaps across streams.
- Report GPU-only, component, and full-application rates with their exact
  measurement boundaries.
- Assess packet loss, numerical correctness, RFI suppression, and source
  retention separately from throughput.

The [protected-beamforming ADR](../docs/adr/0001-coarse-and-fine-protected-beamforming.md)
documents calibration and protection semantics. The
[two-buffer benchmark package](../docs/benchmarks/two-buffers/README.md)
contains archived trial data and its regeneration script.
