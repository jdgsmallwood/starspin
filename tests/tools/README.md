# Validation and test tools

These Python modules support automated tests, numerical parity checks, and
reproducible validation workflows:

- `review_starspin.py` and `check_codif_visibility_parity.py`: deterministic
  CODIF PCAP replay against an independent NumPy visibility reference.
- `check_difx_visibility_parity.py`: independent coarse-channel comparison
  against DiFX 2.9.0 `zerocorr`.
- `generate_codif_fixture.py` and `send_codif_fixture.py`: deterministic CODIF
  test fixture generator and loopback UDP sender.
- `adaptive_detection_reference.py` and `check_adaptive_detection_parity.py`:
  NumPy reference and parity check for signal-eigenmode detection.
- `coarse_pfb_deripple.py` and `fine_frequency_axis.py`: coarse-PFB de-ripple
  validation and fine-channel frequency axis helpers.
- `analyze_delay_samples.py` and `fit_fpga_delay_graph.py`: multi-FPGA delay
  correlation and closure-graph solver.
- `analyze_pulsar_fold.py`, `generate_fine_dada_header.py`, and
  `export_casa_fine_beam_gains.py`: pulsar fold analysis, PSRDADA header
  generation, and CASA bandpass gain conversion helpers.
- `create_pcap.py`: synthetic legacy LAMBDA PCAP generator used by
  `benchmarks/run_benchmarks.py`.

See the [reviewer guide](../../docs/reviewer-guide.md),
[DiFX verification](../../docs/difx-validation.md),
[benchmarks](../../benchmarks/README.md), and
[two-buffer benchmark assets](../../docs/benchmarks/two-buffers/README.md).
