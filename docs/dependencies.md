# starspin dependency provenance

`starspin`'s own source code (including CMake modules under `cmake/`) is MIT
licensed. External dependencies retain their own licenses; the top-level
`LICENSE.md` does not relicense them. Preserve each dependency's license files
and notices when distributing containers or linked binaries.

| Dependency | Source or version selection |
| --- | --- |
| Tensor-Core Correlator (TCC) | Public upstream `13e143301be1059caef7a351c8edb3ff800772c5`, pinned by the `extern/tcc` submodule; optional conda workaround in `README.md` |
| ccglib, cudawrappers, xtensor, xtl, argparse, HighFive, spdlog, libpcap, googletest | Exact gitlinks in `.gitmodules` and the repository tree |
| gpu-filter | ASTRON, CMake revision `2026-09-03`; transitive dependencies declared in its CMake configuration |
| nlohmann/json | Release 3.12.0 fetched by CMake |
| redis-plus-plus | Release 1.3.11 fetched by CMake |
| hiredis | System development package in the core Docker image |
| PSRDADA | SourceForge revision `151198ea3ec4a3a237f51e6217a5a2d7ff39194e` in `Dockerfile` |
| CUDA and cuTENSOR | NVIDIA CUDA 12.8.1 base image and cuTENSOR 2.2 installer; NVIDIA licenses apply |
| cuFFTDx / mathdx | Fetched by `gpu-filter`; NVIDIA license applies |
| HDF5, CasaCore, Boost, FFTW3, libibverbs | Linux distribution packages in `Dockerfile` |
| Python verification libraries | `requirements-test.txt` |

The `Dockerfile` pins major upstream source inputs, while distribution packages
and compatible-version Python ranges can update over time. Record the built
image digest and `python3 -m pip freeze` alongside release archives. Optional
pulsar-analysis tools (DSPSR, PSRCHIVE) are not included in the core image.

Before distributing compiled binaries or container images, confirm the license
obligations of each linked external library (notably GPL-licensed system
libraries such as CasaCore and PSRDADA).
