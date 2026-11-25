# Validation tools

These helpers support automated tests and reproducible reviewer checks. They are
not end-user applications. Keep changes covered by the tests in the parent
folder.

- `review_starspin.py`: deterministic PCAP replay against a NumPy visibility reference.
- `check_difx_visibility_parity.py`: independent DiFX comparison.
- `generate_codif_fixture.py` and `send_codif_fixture.py`: synthetic wire-format fixtures.
- `adaptive_detection_reference.py` and `check_adaptive_detection_parity.py`: detection references.

Benchmark drivers and their native sources live in [benchmarking](../../benchmarks/README.md).

See the [reviewer guide](../../docs/reviewer-guide.md),
[DiFX instructions](../../docs/difx-validation.md), and
[published benchmark evidence](../../docs/benchmarks/two-buffers/README.md).

The remaining calibration, frequency-axis, delay, and pulsar helpers are retained
because automated numerical tests use them. Optional
`lambda_commissioning` integrations require that separately installed package.
