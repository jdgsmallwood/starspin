---
title: 'starspin: GPU-accelerated correlation and beamforming with adaptive spatial filtering'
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
  - name: Centre for Astrophysics and Supercomputing, Swinburne University, Hawthorn, VIC 3122, Australia
    index: 1
  - name: CSIRO, Space and Astronomy, P.O. Box 76, Epping, NSW 1710, Australia
    index: 2
  - name: Fourier Space, Swinburne University, Hawthorn, VIC 3122, Australia
    index: 3
date: 02 December 2026
bibliography: paper.bib
---

# Summary

Radio interferometers combine signals from multiple antennas to measure the sky.
A correlator computes pairwise products of those signals, producing complex
measurements called visibilities. A beamformer weights and sums antenna voltages to shape the array's response,
classically increasing sensitivity toward a target direction.

starspin is an open-source C++ and CUDA package that 
produces astronomical data products, including full-polarisation visibilities
and beamformed voltages, from an interferometer's receiver datastreams.
To track fast-moving interference, starspin also exposes short-term
correlation matrices before beamforming or longer integration, allowing beam
weights or correlation matrices to be updated before averaging (across
antennas, for beams, and time, for visibilities). Its adaptive
beamformer uses the eigenvectors of these matrices to adjust beam weights and
suppress selected interference modes.

The package connects instrument-specific packet ingest and delay correction to
GPU libraries for correlation, beamforming, and optional fine frequency
channelisation. The correlator outputs integrated visibilities in Hierarchical
Data Format version 5 (HDF5) together with the metadata needed to interpret them.
Recorded packets can be replayed through the same processing path for offline
numerical verification.

starspin is being used to commission the
Low-frequency Australian Megametre-Baseline Demonstrator Array (LAMBDA). 

# Statement of need

Satellites transmitting in radio-astronomy bands move rapidly across the sky,
changing the relative phase of their signals across an interferometer's
antennas. Adaptive spatial filtering therefore requires an interference estimate
that updates as each satellite moves. starspin computes correlation matrices
over short intervals so the spatial filter uses a current estimate before the
voltages are combined into a beam or averaged over a longer integration.

For satellites in low Earth orbit, the required update cadence for tracking
radio frequency interference (RFI) depends on the interferometer's baseline
lengths and observing frequency, and can reach the millisecond scale (as longer
baselines and higher frequencies need faster updates). Each short-term correlation
matrix describes how the antenna signals vary together during that interval.
When interference dominates the observation, the eigenvectors corresponding to
the largest eigenvalues estimate the spatial signature of the interference. The adaptive beamformer
uses this estimate to diminish the beam's response to the interference while
optionally protecting an unresolved astronomical source's spatial signature
using the method of @smallwood2026protecting.

# State of the field

GPU correlation is well established in radio astronomy. xGPU implements an
efficient GPU X-engine [@clark2013], ASTRON's Tensor-Core Correlator (TCC)
supplies the correlation library used by starspin [@tcc], and Bifrost provides
a general Python/C++ framework for streaming astronomical pipelines
[@cranmer2017]. These packages operate as standalone correlation engines or
general frameworks; commissioning an interferometer still requires
telescope-specific packet ingest, delay calibration, provenance recording, and
application-specific spatial filtering.

Building on TCC, `ccglib` [@oostrum2025], and ASTRON's `gpu-filter` polyphase
filterbank [@gpufilter], starspin provides a self-contained commissioning
workflow for LAMBDA that couples visibility correlation with short-timescale
spatial RFI filtering. Separating instrument ingest and adaptive filter logic
from the underlying GPU kernels provides the flexibility to prototype and iterate on
RFI-mitigation algorithms without rewriting core correlation or channelisation
code.

# Software design

starspin receives live UDP packets in the CSIRO Oversampled Data Interchange
Format (CODIF) or LAMBDA's legacy packet format via Linux kernel sockets or
`libibverbs`, or replays recorded network packet captures. A host ring buffer
(using lock-free capture slots per network interface card (NIC) in live mode)
sorts packets across time, frequency channel, and input antenna, compensates
fixed whole-packet delays between them, and records and blanks missing packets
before transferring each block to the GPU. On the GPU, starspin scales the 8-bit complex antenna voltages,
converts them to half-precision floating point, applies sub-packet delay
alignment and stream reordering, runs optional fine
channelisation with `gpu-filter`, and forms a correlation matrix for each
channel over a short interval using TCC. When fine channelisation is used, a 32-bin
polyphase filterbank retains 27 distinct frequency centres per oversampled coarse channel to
remove overlap between adjacent channels.

Downstream stages reuse those short-term correlation matrices according to the
application. The commissioning correlator (`starspin_*`) currently accumulates
successive unfiltered matrices without running eigendecomposition and writes
integrated visibilities and metadata to HDF5 files; short-cadence visibilities
can be recorded directly when offline spatial filtering is required [as in
@smallwood2026protecting], and real-time accumulation of spatially filtered
visibilities is a planned addition. The adaptive beamformer (`adaptive_beam`)
computes the eigenvectors of each short-term matrix using NVIDIA's cuSOLVER GPU
linear-algebra library, optionally applies source protection, and updates the
beamforming weights using the spatial filter before beamforming with `ccglib`
[@oostrum2025] to produce both unfiltered and filtered beam voltages. This
allows the beamformer to track moving interference.
A pulsar observing application (`pulsar_fold*`) streams beamformed complex
voltages or detected intensity into Pulsar Distributed Acquisition and Data
Analysis (PSRDADA) ring buffers for downstream folding with `dspsr` [@vanstraten2011].

We provide multiple ways to verify the application's correctness. Packet replay enables verification independently of the telescope.
A NumPy-based reference program decodes synthetic CODIF packets and computes expected fine-channel
visibilities for comparison with the GPU output. A second verification path
compares coarse-channel visibilities against the `zerocorr` utility distributed
with DiFX 2.9.0 [@deller2007; @deller2011] on identical synthetic voltages over matching
sample intervals. The comparison covers every baseline and polarisation product.

# Research impact statement

During LAMBDA commissioning, starspin provides visibilities, beam data, and
diagnostics for checking the telescope's signal chain. starspin produced the
visibilities in the archived LAMBDA36 Orbcomm dataset from observations on 11
June 2026 [@smallwood2026orbcomm]. These visibilities were used to demonstrate
astronomical source protection during adaptive spatial RFI filtering in a paper
accepted to *Publications of the Astronomical Society of Australia* [@smallwood2026protecting].

# AI usage disclosure

Claude Code (Claude Sonnet 4.5, Opus 4.5, and Fable 5) and OpenAI Codex
(GPT 5.4, 5.5, 5.6-Sol, and GPT-6) assisted in creating the LAMBDA
signal-processing pipeline. The lead author reviewed that code and validated it
with the test suite. OpenAI Codex also assisted with build configuration,
verification tooling, documentation, and drafting this manuscript. Google Gemini
(Antigravity) assisted with JOSS submission readiness, including repository
auditing, targeted bug fixes, and manuscript proofreading. Verification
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
