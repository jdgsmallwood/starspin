# Starspin JOSS readiness

Prepared 15 October 2026 against the current [JOSS submission requirements](https://joss.readthedocs.io/en/latest/submitting.html),
[paper format](https://joss.readthedocs.io/en/latest/paper.html), and
[review criteria](https://joss.readthedocs.io/en/latest/review_criteria.html).
Requirements and repository state rechecked on 5 November 2026. The table below
describes the current candidate; dated validation sections retain historical evidence.
The submission is **not yet cleared for submission**. This checklist distinguishes
prepared materials from verification and author decisions still needed.

## Scope and research use

starspin provides visibilities for LAMBDA commissioning and gives the adaptive
beamformer access to short-term correlation matrices before beamforming and
longer integration. The commissioning correlator produced the archived
LAMBDA36 Orbcomm visibilities cited in the paper. The reviewer guide exercises
correlator replay, paired adaptive-beam output, and synthetic two-mode nulling.
The observing install also includes the pulsar application. Site-specific
commissioning records and calibration files are maintained separately.

Authors supplied by the maintainer: Justin Smallwood, Adam Deller, Andrew Jameson,
and Chris Phillips. Affiliations, Justin Smallwood's ORCID, pipeline AI model
history, and acknowledgements were taken at the maintainer's direction from
`phd-thesis-writing/Paper1/Smallwood_Protection_Astronomical_Sources.tex`
(author block and Acknowledgements). Funding is CSIRO's Industry PhD program
in partnership with Fourier Space. No grant identifiers or other ORCIDs were
invented. That related manuscript reports earlier pipeline review; it does not
constitute sign-off on these new preparation changes.

## Evidence and remaining gates

| Item | Status |
| --- | --- |
| MIT licence and contribution/support instructions | Present |
| Public source and readable issue tracker | GitHub API confirmed public, issues enabled, 5 November 2026 |
| Iterative source history | Local history spans May 2025 to October 2026, distributed across months |
| More than six months of public development | Maintainer confirmed on 27 October 2026 that the repository has been public throughout its development history |
| Research use | LAMBDA commissioning and the archived 11 June 2026 LAMBDA36 Orbcomm visibilities are documented in the manuscript |
| Author list | Supplied with affiliations and one ORCID from the related paper; contributions and final consent still to confirm |
| Software citation | Valid CFF 1.2.0; no fabricated article DOI or release date |
| Public recursive dependencies | All ten remaining submodules were among the public dependencies fetched on 5 November; the unused RDMA submodule was subsequently removed |
| Core Docker environment | Fresh non-conda build against unpatched public TCC; current validation is recorded below |
| Python checks | Current validation recorded below; optional integrations remain explicit skips |
| GPU numerical replay | Freshly compiled binary passed independent reference; details below |
| Two-mode filtering | On 25 November 2026 the rebuilt GPU test passed for all 64 samples in both polarizations. See the [reviewer command](reviewer-guide.md#two-mode-spatial-filtering). |
| CI | Python tests, citation validation, Python lint and Python/C/C++/CUDA formatting configured; submission branch awaits hosted execution |
| Paper | Manuscript and bibliography included on the submission branch. Final author review pending |
| Independent colleague rehearsal | Pending; preparation runs by the maintainer's assistant do not satisfy this |
| Release and DOI | GitHub API returned no tags or releases on 5 November; prepare after gates pass |

### TCC dependency: resolved for the standard environment

At the maintainer's request on 5 November, `extern/tcc` was updated to public
upstream default-branch (`master`) commit
`13e143301be1059caef7a351c8edb3ff800772c5`. A separate checkout fetched all eleven
then-configured submodules recursively from their public remotes with this pin;
the unused `rdma-core` submodule was subsequently removed.
The standard non-conda CUDA build uses unpatched upstream source. The optional
conda CUDA-header workaround is a documented environment limitation in
[README](../README.md#known-issue-conda-cuda-installations), rather than an
unavailable release dependency. Earlier local changes were preserved separately.

## Repository-wide validation, 5 November 2026

The candidate is parent commit `d09e454` plus the current cleanup, with unpatched
TCC `13e1433`. Compiled objects were built fresh in `build_joss_cleanup`; downloaded
dependency sources were reused and verified clean. All ten remaining recursive
submodules were among the eleven fetched into a separate checkout from public
remotes before the unused RDMA dependency was pruned.
This validates dependency availability; the final committed source still needs
publication and the independent colleague rehearsal.

The prepared CUDA/DiFX image was reused, not rebuilt during this pass:
`sha256:04b279da9af465270d9f32989b19ac1d72a4713322265205e9b03c3d7081333f`.
It uses GCC 11.4.0, CUDA 12.8.93 and Python 3.10.12 without conda. GPU checks ran
outside the sandbox on an RTX 4060 (sm_89), NVIDIA driver 580.178.04.

- All remaining C++/CUDA test targets built. CTest completed **258 passes and
  one intentional fixture-generator skip**; its separate adaptive detection
  parity check passed. Coverage includes correlation, reassembly, writers,
  delays, coarse/fine adaptive processing, source protection, graph/eager
  equivalence and pulsar pipelines. After relocating tools, CMake regenerated
  successfully and all three affected Python CTest checks passed again.
- After relocating the tools, Python completed **79 passes and three optional
  commissioning-package skips**.
  The single-FPGA and full-array GPU applications, CUDA delay backend, required
  monitor checks and external DiFX compatibility test were explicitly enabled.
- After pruning, Black and Pyflakes checked all **60 Python files** and
  clang-format 14 checked all **106 C/C++/CUDA files**. All passed. CFF validation,
  the retained shell script, local Markdown links, JSON parsing, and
  all eleven benchmark asset checksums also passed.
- Removed 36 one-off scripts and legacy notebooks; relocated 23 tools used by
  tests or retained research analyses. `scripts/` now contains the visibility
  and beam marimo viewers, their reader helper, and instructions. Current
  versions of removed/moved files were preserved in an ignored local archive.
  Both notebook cell graphs executed against reviewer visibility output and
  a known half-precision beam capture; marimo checks passed. Beam-reader
  tests cover bit-pattern decoding, bounded selection and invalid inputs.
- The 5 November folder cleanup archived 67 standalone analysis tools and retained eight
  tested numerical modules under `tests/tools/analysis/`. The UI, packet prototype,
  experimental eigensolver, dated Crab configuration, two historical handoffs,
  obsolete profiling wrappers and superseded TCC patch were archived. Benchmark
  sources and drivers now share `benchmarks/`; benchmarks are excluded from
  installation. Retained analysis function bodies and moved native code tokens
  were verified unchanged.
  All twelve relocated-source benchmark targets rebuilt. After folder pruning,
  the full Python suite again passed 79 tests with three optional skips, all
  eight targeted CTest checks passed, and all eight graph smoke cases passed.
  The relocated application driver completed a real weights-only replay; the
  component driver produced eight processor results from a writable directory.
  The 258-pass full CTest run above is the pre-pruning numerical baseline.
- The rebuilt fine-channelized Starspin replay passed the independent NumPy
  reference for **29,462,400 complex visibilities**: maximum relative RMS
  `9.356035169537428e-6`, maximum autopower-normalized error
  `5.4405872952703035e-5`. Conjugation and missing-scale controls were rejected.
  This fixed-duration replay checks every written row; the row count varies
  between runs (the initial run checked 30,032,640 complex visibilities).
- The rebuilt coarse-only target also passed **11 DiFX integrations / 19,360
  complex visibilities**. All eight graph/eager smoke cases completed across
  coarse/fine processing with source protection off and rank-one protection.
- The updated Apptainer recipe converts the Docker environment instead of
  maintaining a separate incomplete dependency installation. Conversion, GPU
  access and application library loading passed with the prepared image.
  `StarspinPipelineTest.PhysicalInvariants` also passed through the converted SIF.

Evidence is local in `build_joss_cleanup/evidence/` and
`build_joss_cleanup/reviewer-replay-after-prune/reference/comparison.json`. Source hashes,
dependency revisions, binary hashes and the changed-file list are retained there.
No live observing or FPGA state was accessed. These checks do not establish
production NIC capacity or sustained throughput.

### Audit follow-up (6 November 2026)

Fixed the writer's invalid one-slot configuration and benchmark error reporting.
The strengthened delay-setter test also exposed an uninitialized visibility
accumulator; the GPU pipeline now clears it before the first integration.
Projection tests check the known rank-one matrix, and spectra tests check distinct
frequency bins and receiver/beam/polarization order. Both marimo cell graphs now
have synthetic HDF5 execution tests, with viewer dependencies installed in CI.
Removed unused assertion helpers and the vendor-only half conversion check;
combined the duplicate K=0 adaptive run while retaining both assertions.
The eight research-only analysis modules and five dedicated tests are preserved
in the ignored local archive `.local-work/2026-11-06-audit-research-bundle/`.
The de-ripple audit finding is unchanged at the maintainer's request.

Validation: **70 native test passes**, with one intentional adaptive fixture
skip and a separate passing adaptive detection parity check; **64 Python passes**, with 21 environment/optional skips; three separate
viewer cell-graph passes; and eight real processor benchmark results. Formatting,
Python lint and diff whitespace checks passed. The Python container run did not
select GPU application or external DiFX tests. This is targeted validation, not a
repeat of the historical full CTest run. Logs and the archive hash manifest are
under `build_joss_cleanup/evidence/audit-fixes-*`. Concurrent pipeline header
changes were preserved; all seven affected GPU targets were rebuilt and their
tests repeated, with stable header hashes recorded. Changes remain uncommitted.

### Historical dependency exception

On 15 October the superproject recorded TCC `d71f1b4d0f1dc03f02bedde738fc9b80818a42fd`.
On 15 October, recursive initialization failed because ASTRON's remote did not
contain that object. Local source at `36e5edc3bc49772670edb5451f7b397342d26602`
was restored at the maintainer's direction for continued verification. The
historical runs below used that local exception. They do not establish
correctness of the replacement dependency; use the new validation record for
the current pin.

### Historical validation record (before synthetic-fixture replacement)

- Baseline superproject: `b12d9ec` plus the submission-preparation changes.
- Python: isolated environment, tracked Python tests only; 36 passed, 4 skipped.
  Three skips require optional `lambda_commissioning`; one requires the optional
  CUDA delay-test library. Unrelated untracked CryoPAF work was not included.
- Fresh C++/CUDA suites: **73 passed**: Starspin 6, fine-channelized Starspin 11,
  packet/stream-map/CODIF parsing 28, packet reassembly/CODIF ingest 21, writers 6,
  and run audit 1. These are the core reviewer suites, not every companion or
  hardware-specific test in the repository.
- Paper: official Inara renderer compiled a three-page draft; all pages visually
  inspected. Author-confirmation markers are intentional pending inputs.
- CFF: `cffconvert --validate` passed.
- Fresh `build_joss_clean/apps/starspin_1_8` replay: 30,650,400 complex visibilities,
  maximum relative RMS `8.468629503711667e-6`, maximum autopower-normalized error
  `2.1417335667641704e-5`; no missing packets in compared integrations.
  Conjugation and missing-scale negative controls exceeded tolerance.
  Evidence: `build_joss_clean/reviewer-replay/reference/comparison.json`.
- Existing binary replay also passed (31,648,320 complex visibilities); it was
  used first to verify the runner while the fresh environment was being built.
- Fixture SHA-256: `1aa9278e096a44c85be7c9a017f57495e449ca66c22fcdaf1f600277403f8a09`.
- Existing binary SHA-256: `ad118f705b8052cdd2f9739da68ad97fa6790318d07fc888deb0a6893a47dc94`.
- Existing binary evidence: `build/joss-existing-replay/`; this verifies the
  reviewer procedure, not a clean rebuild or current live throughput.
- Dependency downloads used Docker host networking on this machine; numerical
  replay and test execution used networking disabled.
- Fresh environment: Ubuntu 22.04, CUDA 12.8.93, GCC 11, CMake 3.31.6,
  RTX 4060 (sm_89, 8 GiB), NVIDIA driver 580.173.02. The Python tests also passed
  inside the new image with the same four explicit skips.
- Container image ID: `sha256:350c5c558a85a8f0218bdf3e241cc82a1b61d6282db408cfddd0e0f7bdf0f9ff`.
- Preparation logs and package inventory: `build/joss-evidence/` (local artifacts).
- No new telescope capture or FPGA changes were performed.

## External correlation check (19 October 2026)

A freshly built coarse-only Starspin target passed comparison with DiFX 2.9.0's
`zerocorr`: 11 complete integrations, 19,360 complex visibilities, maximum
relative RMS `2.3708038444005157e-8`, and maximum autopower-normalized error
`9.246423825285717e-8`. All compared integrations had zero missing packets;
conjugation, missing-scale, and polarization-swap controls were rejected.
The 15 targeted Python tests passed, including the actual DiFX compatibility
test. See [DiFX verification](difx-validation.md) for commands, provenance,
scope, and remaining coverage. This is synthetic coarse-only validation with
DiFX's utility, not `mpifxcorr`, live delay calibration, or fine-PFB parity.
It retains the existing local TCC dependency exception and does not close the
clean-clone or independent-colleague gates.

## Author completion

Confirm author order, contributions and consent; add other ORCIDs if provided.
Affiliations and funding have been copied from the related paper. Confirm sponsor
involvement, conflicts, and the final preparation AI model identifier. Authors
must actually review and validate the work before asserting human approval.
Keep the commissioning impact claim specific to actual use. Do not claim
external observatory adoption, publications, or independent reproduction without
evidence. The public CODIF fixture is generated by `tests/tools/generate_codif_fixture.py`;
retain that generator and its reproducibility test in the archive.

The paper format is 750–1,750 words. Build it with the
official Open Journals Inara container, inspect the PDF, and resolve all citation
warnings. Record the final author review separately from the PDF build.

## Release and archive procedure

1. Repeat the reviewer guide for the final committed candidate from an
   independent recursive clone. Preserve exact source/submodule revisions,
   container image digest, GPU/driver, test logs, and replay comparison JSON.
2. Complete the colleague rehearsal and author review. Update this checklist,
   the paper, changelog, and citation metadata to match the verified candidate.
3. Check licences and notices for all redistributed dependencies and fixture
   permissions. GitHub source archives do not contain submodule contents;
   preserve dependency source/revisions or separately archived dependencies.
4. Create a release candidate using the agreed version and exact verified
   commit. Confirm public source, issues, contribution instructions, and CI.
5. The corresponding author completes the JOSS submission form and manages
   editor/reviewer correspondence. Current JOSS policy excludes AI-generated
   conversational interactions with editors/reviewers except translation.
6. After review changes, create the final tagged release and archive it with
   Zenodo or an equivalent service. Check archive completeness, obtain its
   version-specific DOI, and record that DOI and version in the review.
7. Add the accepted paper citation/DOI only after assignment; preserve the
   distinction between software-version DOI and paper DOI.

No submission, release publication, tag, DOI, or author approval has been
represented as completed by this preparation work.

## Review follow-up (15 October 2026)

The cleanup removed obsolete commented-out packet processing and unused CMake
scaffolding, shortened the gpu-filter workaround explanation, and corrected
receiver-padding, shared-filter, and test-run instructions. Paper claims remain
limited to the tested Starspin path; author confirmation is still pending.

Review findings and remaining coverage gaps:

- Companion arrival-mask ownership was corrected after this review: metadata is
  copied before input release, with deterministic regression tests in
  `PipelineHarnessSelfTest` and `AdaptivePipelineTests` (see `tests/TESTING.md`).
- The three-second offline replay does not establish sustained buffer-reuse
  behavior under live NIC load, GPUDirect correctness, or production throughput.
- Optional commissioning-package integrations and the GPU delay-library Python
  check remain skipped in the core environment. Run them in their supported
  environment before claiming those integrations are verified.

The local TCC source remains the agreed temporary dependency. A public-clone
rehearsal must wait for a fetchable revision; this cleanup does not resolve it.

Cleanup verification: the core build succeeded; all 73 C++/CUDA tests and 36
Python tests passed, with the same four Python skips. The rebuilt executable
also passed the independent CODIF replay comparison. Logs are saved as
`build/joss-evidence/starspin-tidy-*.log`; replay artifacts are in
`build_joss_clean/tidy-replay/`. No live observing was performed.

Arrival-mask fix verification: both new regressions failed against the previous
code and passed after the ownership change. All 58 tests across the harness,
adaptive, correlate-and-beam, Starspin, fine-channelized Starspin, and writer
suites passed. The adaptive fixture-generator case skips standalone execution;
its separate `AdaptiveDetectionParityPythonCheck` passed and exercised it.
Before/after build and test logs are in `build/joss-evidence/starspin-arrivals-*.log`.

## External configuration and synthetic-fixture validation

Deployment JSON, compiled-in antenna wiring, site launch defaults, operational
records and site-specific notebooks/helpers were preserved in an external local
archive and removed from the public working tree. Paper attribution and required
notices remain. See `deployment.md`; Git history and ignored artifacts are outside
this working-tree cleanup.

The public fixture is generated deterministically by `generate_codif_fixture.py`.
Its new Starspin replay passed an independent comparison of 31,458,240 complex
visibilities (maximum relative RMS 9.36e-6). Packet/reassembly/config tests passed
51 cases; Python passed 39 with four optional skips. The isolated two-process
kernel UDP test received and processed 30,000 packets at about 5,000 packets/s,
with zero reported missing/discarded packets or NIC drops and four finite,
nonzero visibility integrations. This establishes a local socket smoke test,
not physical-NIC throughput or astronomical calibration.

## Reviewer workflow rerun (27 October 2026)

The maintainer confirmed the repository has been public throughout its development
history. The TCC upstream work is shelved; this run retained local TCC revision
`36e5edc3bc49772670edb5451f7b397342d26602` without adding John's proposed patch.

A frozen snapshot of the current uncommitted candidate was built in a new build
directory. Existing fetched dependency sources and the prepared CUDA image were
reused, but compiled objects were not. Unrelated untracked CryoPAF files and
`tests/test_dada_site_metadata.py` were excluded explicitly. The source archive
SHA-256 is `cbb3fccc47d70dfc8279ba1f6767f3e5a9dcd101b1dbfe5fa6591967a85e98d9`.
This identifies the tested source; it is not a published release commit.

- All **75 core C++/CUDA tests passed**: Starspin 6, fine-channelized Starspin 11,
  CPU packet/stream-map/CODIF tests 28, processor tests 21, writers 6, run audit 3.
- Python 3.10 with freshly built, pinned DiFX: **49 passed, 4 skipped**. The skips
  require the optional commissioning package (three) or CUDA delay-test library
  (one). A fresh Python 3.12 container installed the declared test requirements:
  **48 passed, 5 skipped**, with the additional skip being the external DiFX test
  already passed under Python 3.10. CFF 1.2.0 validation passed there too.
- Fine-channelized replay: **28,702,080 complex visibilities**, maximum relative
  RMS `9.355201319730967e-6`, maximum autopower-normalized error
  `5.46492831015539e-5`; comparison passed and both negative controls were rejected.
- Coarse DiFX comparison: **11 complete integrations / 19,360 complex
  visibilities**, maximum relative RMS `2.441710441305532e-8`, maximum
  autopower-normalized error `1.0594101263793658e-7`. All comparisons passed;
  conjugation, missing-scale and polarization-swap controls were rejected.
- No telescope, FPGA or live observing state was accessed.

Evidence: `build/joss-validation-20261027/summary.json` and
`reviewer-evidence.tar.gz` in that directory. The bundle includes source and
dependency archives, file hashes, source/submodule provenance, container and
package identities, commands, per-suite logs/XML, and replay data/reports.
Absolute paths in the logs are container paths under `/evidence`.

**Still open:** commit/push the scoped candidate and workflows, obtain passing
hosted CI, resolve the fetchable TCC dependency and repeat a clean recursive clone,
and have a colleague independently follow the reviewer guide. GitHub reported
zero workflow runs for `feat/difx-correlation-validation` when checked. Local
Python 3.12 checks do not constitute hosted CI or a colleague rehearsal.
