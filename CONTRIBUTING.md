# Contributing

Thank you for your interest in contributing to starspin.

## Setting up a development environment

### Docker (recommended)

The Docker image includes the core starspin dependencies. Build it from the
repository root:

```bash
docker build -t starspin-dev .
docker run --gpus all -it --rm -v "$PWD":/workspace starspin-dev
```

Follow the [reviewer guide](docs/reviewer-guide.md) to configure the core
targets, run the GPU tests, and check the offline replay. Pass an explicit
numeric CUDA architecture and use a fresh build directory. Optional DSPSR and
PSRCHIVE tooling is not included in the container.

### OzStar HPC cluster

```bash
module load cuda/12.6.0 gcc/13.3.0 cmake/3.29.3
mkdir build && cd build
cmake -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=80 ..  # example for an A100
cmake --build . -- -j$(nproc)
```

### Prerequisites

| Dependency | Version | Notes |
| --- | --- | --- |
| CUDA | ≥12.6 | cuSOLVER, cuFFT, cuBLAS, cuTENSOR, NVRTC required |
| cuTENSOR | ≥2.2 | Set `CUTENSOR_ROOT` for a non-standard installation |
| HDF5 | ≥1.10 | With C bindings |
| CasaCore | ≥3.4 | `measures`, `tables`, `scimath`, `scimath_f`, `casa`; set `CASACORE_ROOT` if non-standard |
| PSRDADA | pinned in Dockerfile | `$PSRHOME` points at the install prefix |
| Boost, FFTW3, hiredis | distribution development packages | Required by `gpu-filter` and Redis output dependencies |
| CMake | ≥3.28 | |

Dependencies in `extern/` (TCC, ccglib, cudawrappers, spdlog, xtensor, xtl,
argparse, HighFive, libpcap, googletest) are git submodules — run
`git submodule update --init --recursive` if they are missing.

## Running the tests

```bash
cd build
ctest --output-on-failure                           # after building all test targets
./tests/ProcessorTests                              # run the processor suite
./tests/CorrBeamPipelineTests --gtest_filter='*ExactValues*'  # run a single test
```

GPU tests require a physical NVIDIA GPU. See [tests/TESTING.md](tests/TESTING.md)
for the testing strategy and how to add new tests using the shared harness in
`tests/support/`.

## Code style

- C, C++, and CUDA use `clang-format-14` with the root `.clang-format` configuration.
- Python uses Black 25.1.0 and Pyflakes 3.4.0, pinned in `requirements-dev.txt`.
- CUDA kernels live in `src/spatial.cu` and `include/spatial/spatial.cuh`. New
  kernels should have a corresponding test in `tests/` using the shared pipeline
  harness.
- Template parameters follow the `LambdaConfig<...>` convention; prefer
  extending existing templates over adding duplicate free functions.
- Comments should explain *why* (non-obvious invariants, hardware constraints,
  or CUDA gotchas) and describe how the code currently works, rather than
  narrating change history or restating obvious code.
- Keep [docs/architecture.md](docs/architecture.md) updated in the same change
  when altering pipeline stages, buffer layouts, or component boundaries.

Install the Python development requirements and `clang-format-14`, then run the
same checks as CI from the repository root:

```bash
python3 -m pip install -r requirements-dev.txt
git ls-files -z '*.py' ':!:extern/*' | xargs -0 python3 -m black --check
git ls-files -z '*.py' ':!:extern/*' | xargs -0 python3 -m pyflakes
git ls-files -z '*.c' '*.h' '*.cpp' '*.hpp' '*.cu' '*.cuh' ':!:extern/*' | xargs -0 clang-format-14 --dry-run --Werror
```

To apply formatting, remove Black's `--check` or replace `clang-format-14`'s
`--dry-run --Werror` with `-i`. Include new files explicitly until they are
tracked.

## Opening issues and pull requests

- Use the GitHub issue tracker for bug reports and feature requests.
- For bug reports, include the CUDA device and driver version, the CMake
  configuration used, and a minimal reproducer.
- Pull requests are reviewed on GitHub. Ensure tests pass before requesting
  review.
- All contributions are made under the MIT license.

## Support and governance

This project is maintained by Justin Smallwood. Questions can be directed via
GitHub issues. Community contributions are welcome; the maintainer aims to
respond to issues and pull requests within two weeks.

## Verification

Install `requirements-test.txt` and run `python3 -m pytest -q -ra tests` for the
CPU reference tests. GitHub Actions checks formatting, Python linting, Python
tests, DiFX compatibility checks, and `CITATION.cff` validation. GPU
verification is documented in [docs/reviewer-guide.md](docs/reviewer-guide.md).
