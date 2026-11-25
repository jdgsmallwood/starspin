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
date: 15 October 2026
bibliography: paper.bib
---

# Summary

Radio interferometers combine signals from multiple antennas to measure the sky.
A correlator computes pairwise products of those signals, producing complex
measurements called visibilities. A beamformer weights and sums the antenna
voltages to form a beam.

starspin is used to commission the Low-frequency Australian Megametre-Baseline
Demonstrator Array (LAMBDA). Its correlator produces full-polarization visibilities
from the telescope’s receiver data. The software also makes short-term correlation
matrices available before beamforming or longer integration. Its adaptive
beamformer uses the eigenvectors of these matrices to adjust the beam weights
and suppress selected interference modes.

starspin is an open-source package implemented in C++ and CUDA. It combines
instrument-specific packet handling and delay alignment with GPU libraries for
correlation and optional fine frequency channelization. The correlator writes
integrated visibilities to HDF5 and records the configuration and packet-quality
information needed to interpret them. Recorded packets can be replayed through
the same processing path for numerical checks.

# Statement of need

A satellite’s motion changes the relative phase of its signal across the
antennas. Adaptive spatial filtering therefore needs an estimate of the
interference that can be updated as the satellite moves. starspin computes
correlation matrices over short intervals so that a filter can use the current
estimate before the data is combined into a beam or averaged over a longer
interval.

For satellites in low Earth orbit, tracking radio frequency interference (RFI)
can require updates on the order of milliseconds. Each short-term correlation
matrix describes how the antenna signals vary together during that interval.
When interference dominates one or more spatial modes, the corresponding
eigenvectors estimate its signature across the array. The adaptive beamformer
uses this estimate to reduce the beam’s response to the interference.

# State of the field

GPU correlation is established practice. xGPU implements an efficient GPU
X-engine for radio-astronomy correlation [@clark2013]. ASTRON's Tensor-Core
Correlator (TCC) supplies the correlation library used by starspin [@tcc].
Bifrost provides a broader Python/C++ framework for constructing streaming
astronomical pipelines [@cranmer2017]. These projects address different layers:
a correlation kernel, a reusable accelerator library, and a general streaming
framework, respectively.

starspin reuses TCC and ASTRON's gpu-filter polyphase filterbank [@gpufilter].
A separate instrument application allows receiver routing, boot-dependent
alignment, and capture provenance to evolve without embedding LAMBDA-specific
policy inside a general correlator library. A general framework could also
host these operations, but would still require the instrument adapters and
verification work. starspin provides a concrete commissioning
workflow for the LAMBDA telescope, with a focus on a correlation workflow that
allows for RFI subtraction using spatial filtering.

# Software design

starspin forms a correlation matrix for each frequency channel over a short interval. Each matrix records the correlations between pairs of antenna signals during that interval. The commissioning correlator accumulates successive matrices to produce visibilities over the requested integration time. The adaptive beamformer uses the short-term matrices to estimate the spatial signature of interference. It computes the eigenvectors of each matrix and uses selected modes to adjust the beam weights before combining the antenna signals. This lets the beamformer update its response to moving interference within a longer output integration. The commissioning correlator can skip the eigendecomposition when only visibilities are required.

Both paths use the same packet handling and delay alignment. starspin accepts live packets from the LAMBDA receivers or replays a recorded capture. It aligns samples from different receivers and tracks missing input before transferring the samples to the GPU. When finer frequency resolution is needed, a 32-bin filterbank retains 27 distinct frequency centres per coarse channel because adjacent coarse channels overlap. The visibility output records the frequency geometry, receiver-pair ordering, and polarization mapping needed for calibration.

Packet replay also provides a way to check the correlator independently of the telescope. A NumPy reference decodes synthetic CODIF packets and computes the expected fine-channel visibilities for comparison with the GPU output. A second check uses the `zerocorr` utility distributed with DiFX 2.9.0 [@deller2007]. Both correlators process the same synthetic voltages over matching sample intervals. The comparison covers every baseline and polarization product and uses a normalization derived from the correlator conventions.

# Research impact statement

During LAMBDA commissioning, starspin provides visibilities, beam data, and
diagnostics for checking the telescope’s signal chain. The correlator code now
maintained in starspin produced the visibilities in the archived LAMBDA36
Orbcomm dataset from observations on 11 June 2026 [@smallwood2026orbcomm].
These visibilities were used in a paper submitted to *Publications of the
Astronomical Society of Australia*.

# AI usage disclosure

Claude Code (Claude Sonnet 4.5, Opus 4.5, and Fable 5) and OpenAI Codex
(GPT 5.4, 5.5, 5.6-Sol, and GPT-6) assisted in creating the LAMBDA signal-processing
pipeline. The lead author reviewed that code and validated it with the test
suite. OpenAI Codex also assisted with the present submission's build fixes,
verification workflow, documentation, and paper draft. Preparation checks
include automated Python tests, GPU tests, and an independent visibility
reference.

# Acknowledgements

The lead author is funded by the Commonwealth Scientific and Industrial
Research Organisation (CSIRO) Industry PhD program, in partnership with Fourier
Space Pty Ltd. We acknowledge the Gomeroi people as the Traditional Owners of the land
on which the Narrabri station of LAMBDA is situated. We also acknowledge the
engineers and scientists who have contributed to LAMBDA, and the maintainers of
TCC, gpu-filter, and the other libraries on which starspin depends.

# References
