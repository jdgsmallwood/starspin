# starspin–DiFX correlation verification

This workflow compares the coarse-only `starspin` executable against **DiFX
2.9.0's `mark5access/zerocorr`**, an independent FFTW-based correlation utility
distributed with DiFX. It exercises coarse-channel correlation on synthetic
one-FPGA CODIF data; fine-PFB parity is verified separately by the NumPy
reference in `tests/tools/review_starspin.py`, and distributed `mpifxcorr` /
geometric delay models are outside the scope of this check.

## Build the independent reference

Use DiFX tag `v2.9.0` (commit `39401aa88b24d3084fe683f52d23975a7b5da3d4`) and
build its unmodified `mark5access` package. Prerequisites are a C compiler,
`autoconf`, `automake`, `libtool`, `pkg-config`, FFTW3 development files, Git,
and the repository's Python test dependencies (`requirements-test.txt`).

```bash
git clone --depth 1 --branch v2.9.0 https://github.com/difx/difx.git /tmp/starspin-difx-src
cd /tmp/starspin-difx-src/libraries/mark5access
autoreconf -fi
./configure --prefix=/tmp/starspin-difx-install
make -j4
make install
```

From the repository root, run the CPU-only compatibility test first:

```bash
DIFX_ZEROCORR=/tmp/starspin-difx-install/bin/zerocorr \
  python3 -m pytest -q tests/test_difx_visibility_reference.py
```

This check feeds a synthetic signal with a known quarter-turn phase, unequal
sample values, and a nonzero file offset, verifying complex sign, absolute
power, and full-band normalization against analytic expectations. When
`DIFX_ZEROCORR` is unset, only the external binary test is skipped.

## Run the dataset through both packages

In the [reviewer build environment](reviewer-guide.md), build the coarse target
and run the comparison driver:

```bash
cmake -S . -B build_difx -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build_difx --parallel 2 --target starspin_1_8_coarse
python3 tests/tools/check_difx_visibility_parity.py \
  --zerocorr /tmp/starspin-difx-install/bin/zerocorr \
  --difx-source /tmp/starspin-difx-src \
  --binary build_difx/apps/starspin_1_8_coarse \
  --output-dir build/difx-validation
```

Substitute the numeric CUDA architecture for your GPU. If using Docker, mount
the DiFX source and install directories at the same paths or build DiFX inside
the container. Output directories must be new and contain no whitespace. Each
integration runs 1,760 small DiFX jobs and takes several minutes.

Omitting `--binary` runs only the CPU DiFX-vs-NumPy gate (setting
`starspin_vs_difx_passed: null` in `comparison.json`). Pass `--integrations 1`
for a quick smoke check; the default compares at least ten complete
integrations.

The driver generates seeded, quantized shared noise with distinct complex gains
and independent receiver noise across 20 input streams (ten dual-polarization
receivers, eight coarse channels, 55 packed baselines, and all four polarization
products XX, XY, YX, YY). Two extra blocks provide startup and EOF margin in a
finite PCAP. Every emitted GPU integration must be complete, within the fixture,
and nonoverlapping, matched by sample counter.

An independent CODIF decoder checks the PCAP against the canonical integer array
before converting to VDIF. Conversion preserves every integer sample and rejects
clipping, requantization, incomplete frames, missing packets, or unsupported
channel geometry.

## Conventions and acceptance

`starspin` accumulates `x_{i,p} * conj(x_{j,q})`. Each DiFX input holds one
complex 8-bit channel with 64 samples per frame, offset-binary I/Q, and a
32-byte VDIF header. Format string `VDIFC_128-390625m27-1-8` encodes the exact
sample rate `25000000 / 27` Hz at synthetic epoch 2000-01-01. Each integration
is sliced before VDIF packing while preserving the starting sample in its frame
counter, with two trailing zero guard frames (excluded from the requested FFT
count) to avoid a DiFX 2.9 short-file reader edge case on late seeks.

The analytic normalization follows directly from the pinned DiFX source:

1. `format_vdif.c` reconstructs 8-bit values as `(byte - 128) / 3.3`. The runner
   unsets `SYMMETRIC_8_BIT_VDIF` in the child environment to keep that
   convention fixed.
2. `zerocorr.c` scales each complex FFT by `0.5 / FFT_length`, forms
   `FFT(x) * conj(FFT(y))`, and averages across FFTs.
3. Summing all 64 spectral bins and multiplying by
   `4 * integration_sample_count * 3.3^2 * 128^2` recovers `starspin`'s
   accumulated voltage units by Parseval's identity (where `128^2` restores the
   fixture's CODIF scale exponent 7). DiFX text output carries seven significant
   digits.

Acceptance requires every integration to achieve relative complex RMS error
below `1e-3` and maximum autopower-normalized complex error below `2e-3`, with
DiFX's two independent autopowers matching input powers within `1e-3`.
Conjugation, missing-scale, and polarization-swap negative controls must fail
acceptance, and nonfinite output or incomplete FFT counts fail the run.

## Output artifacts

`check_difx_visibility_parity.py` writes `fixture.json`, canonical I/Q, PCAP,
VDIF inputs, DiFX configs/logs/spectra, `provenance.json`, `starspin` outputs
and audit files, `difx_visibilities.npz`, `comparison.png`, and
`comparison.json` into `--output-dir`.

References: [DiFX source](https://github.com/difx/difx/tree/v2.9.0/libraries/mark5access),
[zerocorr documentation](https://difx.readthedocs.io/en/latest/sources/difx_files.html#zerocorr),
[starspin output conventions](starspin-output.md).
