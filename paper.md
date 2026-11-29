---
title: 'starspin: GPU correlation and adaptive spatial filtering for LAMBDA commissioning'
tags:
  - C++
  - CUDA
  - radio astronomy
  - interferometry
  - telescope commissioning
authors:
  - name: Justin Smallwood
    orcid: 0009-0006-4111-7610
    affiliation: "1, 2"
  - name: Adam Deller
    affiliation: "1, 3"
  - name: Andrew Jameson
    affiliation: 3
  - name: Chris Phillips
    affiliation: 2
affiliations:
  - name: Centre for Astrophysics and Supercomputing, Swinburne University, VIC 3122, Australia
    index: 1
  - name: CSIRO, Space and Astronomy, P.O. Box 76, Epping, NSW 1710, Australia
    index: 2
  - name: Fourier Space, Swinburne University, Hawthorn, VIC 3122, Australia
    index: 3
date: 28 November 2026
bibliography: paper.bib
---

# Summary

Radio interferometers combine signals from multiple antennas to measure the sky.
A correlator computes pairwise products of those signals, producing complex
measurements called visibilities. A beamformer weights and sums the antenna
voltages to form a beam.

starspin is an open-source C++ and CUDA package used to commission the
Low-frequency Australian Megametre-Baseline Demonstrator Array (LAMBDA). Its
correlator produces full-polarization visibilities from the telescope's receiver
data. To track fast-moving interference, starspin also exposes short-term
correlation matrices before beamforming or longer integration. Its adaptive
beamformer uses the eigenvectors of these matrices to adjust beam weights and
suppress selected interference modes.

The package connects instrument-specific packet ingest and delay alignment to
GPU libraries for correlation, beamforming, and optional fine frequency
channelization. The correlator writes integrated visibilities to HDF5 together
with the configuration and packet-quality metadata needed to interpret them.
Recorded packets can be replayed through the same processing path for offline
numerical verification.

# Statement of need

Satellites transmitting in radio-astronomy bands move rapidly across the sky,
changing the relative phase of their signals across an interferometer's
antennas. Adaptive spatial filtering therefore requires an interference estimate
that updates as each satellite moves. starspin computes correlation matrices
over short intervals so the spatial filter uses a current estimate before the
voltages are combined into a beam or averaged over a longer integration.

For satellites in low Earth orbit, tracking radio frequency interference (RFI)
can require updates on the order of milliseconds. Each short-term correlation
matrix describes how the antenna signals vary together during that interval.
When interference dominates one or more spatial modes, the corresponding
eigenvectors estimate its signature across the array. The adaptive beamformer
uses this estimate to reduce the beam's response to the interference while
optionally protecting an unresolved astronomical source's spatial signature.

# State of the field

GPU correlation is established practice. xGPU implements an efficient GPU
X-engine for radio-astronomy correlation [@clark2013]. ASTRON's Tensor-Core
Correlator (TCC) supplies the correlation library used by starspin [@tcc].
Bifrost provides a broader Python/C++ framework for constructing streaming
astronomical pipelines [@cranmer2017]. These projects address different layers:
a correlation kernel, a reusable accelerator library, and a general streaming
framework, respectively.

starspin builds on TCC and ASTRON's `gpu-filter` polyphase filterbank
[@gpufilter]. Keeping LAMBDA's receiver routing, boot-dependent delay alignment,
and capture provenance in a dedicated instrument application leaves those
underlying libraries reusable while supporting commissioning workflows. Although
a general streaming framework could host these operations, it would still
require the same instrument adapters and numerical verification. starspin
provides a self-contained commissioning workflow for LAMBDA that combines
visibility correlation with short-timescale spatial RFI filtering.

# Software design

starspin receives live UDP packets via Linux kernel sockets or `libibverbs`, or
replays recorded PCAP files through the same ingest path. A lock-free host ring
buffer assembles packets across frequency channels and FPGA boards, aligns
whole-packet FPGA delays, and records missing packets before transferring each
block to the GPU. On the GPU, starspin scales and reorders the 8-bit complex
antenna voltages, applies optional pre-correlation fine channelization with
`gpu-filter`, and forms a correlation matrix for each channel over a short
interval using TCC. When finer frequency resolution is required, a 32-bin
polyphase filterbank retains 27 distinct frequency centres per coarse channel to
remove overlap between adjacent coarse channels.

Downstream stages reuse those short-term correlation matrices according to the
application. The commissioning correlator (`starspin_*`) accumulates successive
matrices to produce integrated visibilities without running eigendecomposition,
and writes frequency geometry, receiver-pair ordering, polarization mapping, and
run provenance to HDF5. The adaptive beamformer (`adaptive_beam`) computes the
eigenvectors of each short-term matrix with cuSOLVER, optionally restricts mode
selection to the orthogonal complement of a protected source signature, and
applies the resulting spatial filter before beamforming with `ccglib`. This
allows the beamformer to track moving interference within a longer output
integration. A pulsar application (`pulsar_fold*`) feeds beamformed complex
voltages or detected intensity into PSRDADA ring buffers for downstream folding.

Packet replay enables verification independently of the telescope. A NumPy
reference decodes synthetic CODIF packets and computes expected fine-channel
visibilities for comparison with the GPU output. A second verification path
compares coarse-channel visibilities against the `zerocorr` utility distributed
with DiFX 2.9.0 [@deller2007] on identical synthetic voltages over matching
sample intervals. The comparison covers every baseline and polarization product
using an analytic normalization derived from Parseval's identity and both
correlators' scaling conventions.

# Research impact statement

During LAMBDA commissioning, starspin provides visibilities, beam data, and
diagnostics for checking the telescope's signal chain. starspin produced the
visibilities in the archived LAMBDA36 Orbcomm dataset from observations on 11
June 2026 [@smallwood2026orbcomm]. These visibilities were used in a paper
submitted to *Publications of the Astronomical Society of Australia*.

# AI usage disclosure

Claude Code (Claude Sonnet 4.5, Opus 4.5, and Fable 5) and OpenAI Codex
(GPT 5.4, 5.5, 5.6-Sol, and GPT-6) assisted in creating the LAMBDA
signal-processing pipeline. The lead author reviewed that code and validated it
with the test suite. OpenAI Codex also assisted with build configuration,
verification tooling, documentation, and drafting this manuscript. Verification
checks include automated Python tests, GPU tests, and independent visibility
references.

# Acknowledgements

The lead author is funded by the Commonwealth Scientific and Industrial
Research Organisation (CSIRO) Industry PhD program, in partnership with Fourier
Space Pty Ltd. We acknowledge the Gomeroi people as the Traditional Owners of
the land on which the Narrabri station of LAMBDA is situated. We also
acknowledge the engineers and scientists who have contributed to LAMBDA, and the
maintainers of TCC, `gpu-filter`, and the other libraries on which starspin
depends.

# References
