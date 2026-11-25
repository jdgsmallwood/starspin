# Adaptive beamforming

Spatial RFI suppression for beamformed observations, including the correlation
needed to estimate spatial filters.

## Language

**Beam steering**:
Alignment of antenna signals in phase so their sum follows a selected sky
direction. Calibration gains can also correct the receiver responses in that sum.

**Observing run**:
A period of live packet capture or file replay that produces a set of observation
outputs. Several observing runs can share one verified FPGA boot and delay solution.

**Coarse channel**:
A frequency channel supplied by the FPGA channelizer, before further fine
channelization.

**Fine channel**:
A narrower frequency channel formed by subdividing a coarse channel.

**Decomposition granularity**:
The frequency resolution at which separate covariance eigendecompositions are
computed: coarse-channel or fine-channel resolution.

**Nulling rank**:
The number of spatial eigenmodes removed by a filter.
_Avoid_: Number of ranks.

**Eigenmode history**:
A time series of eigenvalues and their associated eigenvectors, used to study
which spatial modes to suppress or preserve.

**Protected solar signal**:
The desired astronomical contribution from the Sun that RFI mitigation must
preserve.

**Rank-1 source protection**:
Preservation of an assumed unresolved source's spatial signature by selecting
the nulled modes from the covariance restricted to that signature's orthogonal
complement. Rank one describes the protected signature, not the nulling rank.
