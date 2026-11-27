# Starspin output conventions

Starspin writes HDF5 visibilities plus mapping and run-audit metadata. The core
writer is `HDF5VisibilitiesWriter` in `include/spatial/writers.hpp`; the application
adds channelization and integration attributes in `apps/starspin.cu`.

| Dataset | Meaning |
| --- | --- |
| `visibilities` | Float32 array `[integration, channel, baseline, polarization 1, polarization 2, real/imaginary]` |
| `vis_seq_nums` | Integer start and end sample counters; end is the start of the final 64-sample packet |
| `vis_missing_nums` | Float32 columns: missing packets, total packets, missing percentage |
| `baseline_receiver_indices` | Explicit receiver-index pair for each packed baseline |
| `baseline_antenna_ids` | Physical antenna IDs corresponding to each receiver pair |
| `audit/run_manifest_json` | Command, normalized configuration, input-file contents and provenance |

Read the baseline arrays rather than guessing physical antenna order. Packed
receiver pairs enumerate `(i,j)` for `j=0..N-1`, `i=0..j`; there are `N(N+1)/2`
baselines. Products use the convention `sum_t x_i,p(t) * conj(x_j,q(t))`, as
checked by `tests/tools/check_codif_visibility_parity.py`. The last axis is real,
then imaginary. Polarization indices refer to the captured stream map; do not
infer a sky basis or Stokes products from the index alone.

Visibilities are accumulated correlations in scaled input-sample units, not Jy
and not automatically normalized by the integration duration. Gain application
is optional. Missing-packet counts must be consulted before interpreting output;
no automatic correction converts missing samples into a fully sampled
measurement. Count columns are Float32, so large values have limited integer
precision. `mjd_start` is writer construction time, not an authoritative
astronomical timestamp. Use packet timing and sample counters for precision
alignment of real observations.

Fine-channelized Starspin records `fine_fft_channels=32`,
`fine_channels_per_coarse=27`, and `first_raw_fine_bin=3`. Under the LAMBDA
frequency plan, the centre for coarse channel `c` and FFT-shifted bin `k` is
`c * 781250 + (k - 16) * (781250 / 27)` Hz, for `k=3..29`. Channels are ordered
coarse-first, then fine. Use `unique_processing_frequencies_hz` in
`tests/tools/fine_frequency_axis.py` for this layout. Older 28-bin captures require
their own metadata-aware interpretation. Coarse-only targets have eight output
channels and disable the fine PFB.

The fine PFB zero-pads the look-ahead at each correlation block boundary. This
introduces a boundary transient and is represented in the numerical reference;
it is not a continuous-history filter across blocks. Receiver pruning also
varies by build: four-FPGA targets with at least 40 coarse channels require the
canonical stream map and process 36 connected receivers, producing 666 baselines.

The shared parser accepts options used by companion applications. Starspin does
not produce beams, pulsar folds, eigenvectors, or RFI-projected products. Treat
special-NIC and GPUDirect modes as separate hardware verification configurations.

## Eight-channel antenna voltage recorder

Build the direct-to-disk diagnostic with
`cmake --build build --target record_voltages_4_8`. It takes the four-FPGA
Starspin host capture or PCAP replay arguments. For a live run, use the eight
coarse selectors read back from the boards, the delay file for their verified
boot, and a new output filename. For example, with the station environment
variables set:

```sh
build/apps/record_voltages_4_8 -i 0,1,2,3 --capture-backend ibverbs \
  -c "$STATION_CONFIG" --stream-antenna-map "$STREAM_MAP" \
  -y "$BOOT_DELAYS" -f "$FIRST_COARSE" --obs-length 1000 \
  -v "$CAPTURE_DIR/crab-coarse-iq.h5"
```

The recorder strips packet headers and preserves the FPGA's signed 8-bit I/Q
and per-packet scale factors. It writes all 40 receiver slots in raw input order,
including both polarizations. No gains, subpacket delay correction, or fine
channelizer are applied. Use `audit/forward_stream_mapping` for physical
antenna and polarization labels. The run manifest includes the supplied config
and delay file. Keep the boot verification, channel readbacks and delay closure
with the file.

| HDF5 field | Interpretation |
|---|---|
| `iq` | Signed bytes indexed by block, coarse channel, packet, FPGA input, time (0–63), receiver slot (0–9), raw polarization, I/Q. |
| `scale` | Signed 16-bit factor for each block, coarse channel, packet, FPGA input, receiver slot and polarization. Multiply each I and Q by this factor in a wider type to restore native voltage units. |
| `arrived` | One validity flag per block, channel, packet and FPGA. A missing packet has flag 0 and zero I/Q and scales. Its time slot stays in the array. |
| `packet_time[..., 0]` | First sample counter from each received packet, before delay correction. Add the within-packet time index to get the individual sample counter. |
| `packet_time[..., 1]` | For CODIF, the exact header time of the packet's first sample in integer nanoseconds since 2000-01-01 00:00:00 UTC, using the firmware's epoch/seconds/frame convention. Add `1080 * time_index` ns. For legacy packets this field is UINT64_MAX. Both fields are UINT64_MAX for a missing packet. |
| `first_sample` | Nominal first FPGA-input-0 counter of each assembled block. Use the per-packet fields for measured times. |
| `packet_delay_samples`, `residual_delay_samples` | Whole-packet offset used for assembly and remaining sample delay, in FPGA input order. Their sum is the supplied delay. |

**UTC for legacy packets.** A legacy packet contains a sample counter only.
To attach a measured UTC reference from the same boot, pass
`--utc-anchor anchor.json` with integer fields `fpga_id`, `sample_count` and
`unix_ns`. The recorder stores that reference as `utc_anchor_json`. For the
anchor FPGA, sample time in Unix nanoseconds is
`unix_ns + (counter - sample_count) * 1080`, using signed integer arithmetic.
To use another FPGA, first put its counter on the anchor FPGA's timeline by
subtracting its full configured delay and adding the anchor FPGA's delay.
Without a verified reference the legacy recording supports relative timing
only. CODIF absolute accuracy also depends on the FPGA clock synchronization.
Disk write times never enter either calculation.

**Disk capacity and stalls.** Eight overlapping FPGA coarse channels at one
complex sample per 1,080 ns require 1.185 GB/s for the I/Q payload. The scales,
timestamps and masks bring this to about **1.212 GB/s**, or **1.21 TB for
1,000 s**, plus HDF5 overhead. The writer runs on a separate thread and keeps
ownership of each buffer until its write completes. With the default eight
assembly buffers and 256 packets per block, it can hold six blocks, including
the active write. That is about **106 ms of signal** when starting with an empty
queue. Existing backlog reduces that margin. The CMake setting
`NR_OBSERVING_PACKET_BUFFERS` changes this capacity at build time.

On queue exhaustion the recorder stops accepting blocks, drains the accepted
blocks in order once I/O resumes, and exits nonzero. A write error also returns
nonzero. Read only block indices below the `blocks_written` attribute. A normal
close sets `finished=1`. A queue overflow leaves `finished=0` and sets
`writer_overflow=1`. Check `arrived` even on a normal close. A successful
close can include network packet loss. These markers describe ordinary
shutdown and write errors when the file remains readable. A filesystem or
power failure can also damage the HDF5 file itself.
