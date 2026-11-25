# Benchmarks

Native benchmark sources live in `native/`. Most targets are defined in
`benchmarks/targets.cmake` to share application build settings; their executables are
written to `build/apps/` and are not installed by `cmake --install`. The internal
`benchmark_processor` harness is defined in `tests/CMakeLists.txt` and writes its
executable to `build/tests/`.

Use the [reviewer environment](../docs/reviewer-guide.md) and an explicit GPU
architecture. For example, after configuring an RTX 4060 build:

```bash
cmake --build build --parallel 2 --target bench_weights_pipeline_40 bench_adaptive_beam_4_40
python3 benchmarks/adaptive_graphs.py \
  build/apps/bench_weights_pipeline_40 build/graph-results \
  --modes coarse fine --buffers 1 --protection off rank-one \
  --blocks 32 --repeats 1 --dry-run
```

Inspect the planned cases, then remove `--dry-run` to execute. Use a new result
folder for each run. The graph runner interleaves eager/graph pairs, records
configuration and logs, checks graph counts and byte/time accounting, and returns
failure if any case fails. Short runs establish compatibility, not sustained
production capacity. This GPU-only benchmark excludes packet parsing and output
writing.

`adaptive_beam.py` runs synthetic full-application comparisons, including paired
beam outputs. `run_benchmarks.py` runs component benchmarks. Use `--help` for case
selection and build the named targets first. These runners use fixtures and
references in `tests/tools/`; execute them from a complete source checkout.

For performance measurements:

- Run one GPU workload at a time. Record source/dependency revisions, build options,
  GPU/driver/toolkit versions, dimensions, buffers, and calibration/protection modes.
- Use repeated interleaved trials with identical settings. Keep failed or
  out-of-memory configurations visible; changing dimensions invalidates a pair.
- Separate startup, JIT, graph instantiation, and warmup from steady-state timing.
  Summed GPU durations are not wall time when work overlaps.
- Report GPU-only, component, and full-application rates with their actual boundaries.
  Tracing overhead must be measured before drawing performance conclusions.
- Verify live FPGA boot state, matching delays and graph closure, and board channel
  readbacks using [AGENTS.md](../AGENTS.md) before interpreting live results.
  Consecutive captures reuse the verified state. Preserve this provenance with results.
- Assess packet loss, numerical correctness, RFI suppression, and source retention
  separately from throughput. Geometric or unity-gain protection does not establish
  retention of the measured astronomical signal.

The [protected-beamforming design](../docs/adr/0001-coarse-and-fine-protected-beamforming.md)
describes calibration and protection semantics. The fixed
[two-buffer publication package](../docs/benchmarks/two-buffers/README.md) includes
its own data and regeneration script. Generated benchmark/profiler outputs are
local artifacts and remain ignored.

Legacy plotting/profiling wrappers and machine-specific handoffs were archived.
