# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `starspin_*` correlation-only applications (coarse and fine-channelized variants) writing HDF5 visibilities with embedded run provenance and stream mappings.
- `adaptive_beam` application supporting weights-only, coarse, and fine covariance decomposition with optional rank-one source protection and paired unfiltered/filtered complex-voltage output.
- LAMBDA CODIF (`0x03BB` and metadata-ID-0) wire-format ingest alongside legacy LAMBDA packets, with kernel socket, `libibverbs` CPU-ring, and PCAP replay backends.
- Pre-correlation fine channelization via ASTRON's `gpu-filter` polyphase filterbank across all GPU pipelines, including coarse-PFB amplitude de-ripple validation.
- Eight-channel fine-voltage HDF5 recorder (`record_voltages_4_8`) and delay capture/correlation diagnostics.
- Offline numerical verification against an independent NumPy reference (`tests/tools/review_starspin.py`) and DiFX 2.9.0 `zerocorr` (`tests/tools/check_difx_visibility_parity.py`), plus an isolated kernel-UDP loopback guide.
- Optional Redis/Grafana live monitoring stack (`monitoring/`) and marimo HDF5 visibility and beam viewers (`scripts/`).
- Reproducible adaptive-beam and component benchmark runners (`benchmarks/`).
- Automated CI checks for formatting (`clang-format-14`, Black), linting (Pyflakes), Python tests, DiFX compatibility, and `CITATION.cff` validation.

### Changed

- Replaced GPL-licensed CMake find modules with an MIT-licensed `cmake/find_casacore.cmake` module and removed the unused CFITSIO build dependency.
- Standardized runtime site configuration around external JSON/CSV inputs (`--config-file`, `--stream-antenna-map`, `--gains`, `--delay-file`) with root example/template files.
- Pinned `extern/tcc` to public upstream commit `13e143301be1059caef7a351c8edb3ff800772c5` and documented the optional conda CUDA-header patch separately.
- Updated `apptainer.def` to convert the core Docker image directly so both container runtimes share the same dependencies.

### Fixed

- Fixed visibility accumulator initialization, writer ring minimum-slot validation, arrival-mask copy ordering prior to input-buffer release, HDF5 eigenmode `DIMENSION_LABELS` formatting, empty-buffer flush safety in `HDF5BeamFFTWriter`, and pipeline/cuTENSOR resource cleanup.
- Fixed shadowed loop bounds in `tests/test_pipeline.cu`, `print_eigenmode_stats` coarse-mode indexing, and `RFI_MITIGATE` beam-steering refresh in `LambdaPulsarFoldPipeline`.

## 0.1.0 - 2026-08-12

Initial development milestone of the LAMBDA GPU signal-processing pipeline.

### Added

- Real-time UDP packet capture (`KernelSocketPacketCapture`), PCAP replay (`PCAPPacketCapture`, `PCAPMultiFPGAPacketCapture`), and lock-free ring-buffer packet reassembly (`ProcessorState`) with FPGA delay alignment and missing-packet accounting.
- Compile-time `LambdaConfig<...>` pipeline parameterization and GPU pipelines (`LambdaGPUPipeline`, `LambdaCorrBeamOnlyGPUPipeline`, `LambdaAdaptiveBeamformedSpectraPipeline`, `LambdaAntennaSpectraPipeline`, `LambdaBeamformedSpectraPipeline`, `LambdaProjectionPipeline`, `LambdaPulsarFoldPipeline`) using TCC, `ccglib`, cuTENSOR, cuSOLVER, and cuFFT.
- Asynchronous HDF5, PSRDADA, and Redis output writers.
- Shared pipeline test harness (`tests/support/`) and C++/CUDA GTest suites.

[Unreleased]: https://github.com/jdgsmallwood/cuda-spatial-filtering/commits/main
