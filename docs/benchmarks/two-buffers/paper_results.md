# Beamforming method comparison with two GPU buffers

## Methods

All five beamforming configurations were measured with two GPU buffers on an
NVIDIA RTX 4000 Ada (20 GiB), using CUDA 12.8.93 over PCIe Gen 3 x16. Synthetic
input comprised 40 receiver slots, two polarizations, and 40 coarse channels.
Each block contained 16,384 time samples per coarse channel (104,857,600 bytes
of complex int8 payload). A 32-bin polyphase filterbank retained 28 bins per
coarse channel (`NR_FINE_CHANNEL_EDGE_TRIM=2`, without extra lower-bin trim),
producing 1,120 fine channels with 512 samples per channel. Paired unfiltered
and filtered beam outputs were formed for each polarization; the weights-only
baseline used identical weights for both outputs. Adaptive modes nulled rank
two, with rank-one spatial protection enabled or disabled (using a uniform
synthetic signature).

Each eager and CUDA Graph configuration was measured three times over 192 blocks
after warmup, with graph instantiation excluded from timing. All 30 trials from
the randomized, interleaved matrix succeeded, and all 15 graph trials recorded
two captured graphs. Throughput is reported as decimal GB/s of useful input
payload, covering H2D transfers and GPU compute while excluding packet parsing
and output writing. Reported values are medians with observed minimum and
maximum ranges across the three repeats (observed extrema, not confidence
intervals).

## Results

With two GPU buffers, graph-enabled median throughput was 11.872 GB/s for
weights-only, 9.508 GB/s for unprotected coarse decomposition, and 9.407 GB/s
for protected coarse decomposition. Fine decomposition reached 3.871 GB/s
without protection and 3.718 GB/s with protection. Matched eager medians were
11.863, 9.477, 9.379, 3.875, and 3.725 GB/s, respectively. Graph versus eager
median differences were below 0.4% in every configuration, so method choice
dominates throughput at this buffer count.

## Figure caption

**Two-buffer beamforming throughput.** Median input payload throughput for
weights-only, coarse, and fine decomposition with two GPU buffers in every case.
Grey and blue bars denote eager and CUDA Graph execution. Error bars show the
observed minimum and maximum of three 192-block trials (small ranges may be
hidden by the bar edges). Adaptive modes null rank two; protected configurations
preserve a rank-one synthetic spatial signature. Timing includes H2D transfers
and GPU compute and excludes packet parsing and output writing.

## Scope and verification

This dataset covers the two-buffer GPU-only comparison only; other buffer
counts, kernel profiles, full-application replays, live RFI suppression, solar
retention, and correlation-only `starspin` benchmarks are outside its scope.
`build_publication.py` verifies trial counts, captured-graph counts, byte/time
arithmetic, and SHA-256 hashes against `input_provenance.json`.
