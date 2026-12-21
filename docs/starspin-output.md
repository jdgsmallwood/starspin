# starspin output conventions

`starspin` writes HDF5 visibilities together with baseline mappings and
run-audit metadata. The core writer is `HDF5VisibilitiesWriter` in
`include/spatial/writers.hpp`; `apps/starspin.cu` attaches channelization and
integration attributes.

| Dataset | Meaning |
| --- | --- |
| `visibilities` | Float32 array `[integration, channel, baseline, polarization 1, polarization 2, real/imaginary]` |
| `vis_seq_nums` | Integer start and end sample counters; end is the start of the final 64-sample packet |
| `vis_missing_nums` | Float32 columns: missing packets, total packets, missing percentage |
| `baseline_receiver_indices` | Explicit receiver-index pair for each packed baseline |
| `baseline_antenna_ids` | Physical antenna IDs corresponding to each receiver pair |
| `audit/run_manifest_json` | Command, normalized configuration, input-file contents, and provenance |

Read `baseline_receiver_indices` and `baseline_antenna_ids` to map packed
baseline indices to physical antennas. Packed receiver pairs enumerate `(i, j)`
for `j = 0..N-1`, `i = 0..j`, giving `N(N + 1) / 2` baselines. Visibility
products use the convention `sum_t x_{i,p}(t) * conj(x_{j,q}(t))`, verified by
`tests/tools/check_codif_visibility_parity.py`. The trailing axis is real
followed by imaginary. Polarization indices refer to the captured stream map;
mapping to a sky basis or Stokes products requires the external calibration
metadata.

Visibilities are accumulated correlations in scaled input-sample units (uncalibrated
flux units, unnormalized by integration duration). Applying calibration gains is
optional. Inspect `vis_missing_nums` before interpreting output because missing
packets are accumulated as zeros without automatic rescaling, and Float32 counts
lose integer precision at large totals. `mjd_start` records when the writer was
constructed; use packet timing and sample counters for astronomical alignment.

Fine-channelized `starspin` records `fine_fft_channels=32`,
`fine_channels_per_coarse=27`, and `first_raw_fine_bin=3`. Under the LAMBDA
frequency plan, the centre frequency for coarse channel `c` and FFT-shifted bin
`k` is `c * 781250 + (k - 16) * (781250 / 27)` Hz for `k = 3..29`. Channels are
ordered coarse-first, then fine. Use `unique_processing_frequencies_hz` in
`tests/tools/fine_frequency_axis.py` to compute this grid. Coarse-only targets
disable the fine PFB and output eight channels.

The fine PFB zero-pads its trailing look-ahead at each correlation block
boundary, introducing a deterministic block-boundary transient that is modeled
by the numerical reference. Receiver pruning depends on the target: four-FPGA
targets with at least 40 coarse channels require a canonical stream map and
correlate 36 connected receivers (666 baselines).

With the default HDF5 output, the shared CLI parser accepts options used by companion applications (beamforming,
eigendecomposition, and pulsar folding); `starspin` itself writes visibilities
and audit metadata only.

## PSRDADA visibility output

Pass `--vis-dada-key KEY` to send integrations to an existing PSRDADA ring.
Keys are hexadecimal, with an optional `0x` prefix. HDF5 is the default output.
The ring mode uses the same correlator and accepts live or PCAP input.
The HDF5 filename option (`-v`) and the Redis monitor (`--monitor`) select
features of the HDF5 writer and cannot be combined with ring output.

For the default `starspin_4_8` build, create the ring in a separate terminal:

```sh
dada_db -w -g 0 -k face -n 8 -b 5667872
```

Keep that process running for the lifetime of the GPU allocation. Start the
reader in the same IPC namespace with access to the same GPU. Add
`--vis-dada-key face --accumulation-length 1` to the normal Starspin observing
or replay command. At the default 256 packets per correlation block this
produces one integration per 16,384 input samples (about 17.7 ms). A full ring
applies backpressure to capture. The reader must drain it through end-of-data,
including while it saves event clips. Stop the persistent allocator after
both applications have disconnected.

### Reader format (starspin-vis-v1)

The HDU header contains one NUL-terminated UTF-8 JSON object padded with zero
bytes. Check `format` before decoding. The header supplies the visibility
`shape`, coarse frequency plan, fine FFT and retained bins, receiver antenna
IDs, FPGA input order, stream permutations, applied-gain flag and file, packet
delay solution and integration settings. Set the station configuration's
`frequency_plan` for physical frequencies. A zero `coarse_bandwidth_hz` means
the frequency spacing was unspecified. For a fine bin, add
`(raw_bin - fine_fft_channels / 2) * coarse_bandwidth_hz / 27` to the coarse
centre `base_frequency_hz + coarse_index * coarse_bandwidth_hz`. Empty
permutations indicate hardware order. Otherwise index the permutations by
`2 * output_receiver + output_pol` to find the input receiver and polarization.
Use the packed baseline order and visibility convention above.

Each full data block holds one integration in little-endian order on x86-64:

| Byte offset | Type | Contents |
| --- | --- | --- |
| 0 | uint64 | First packet sample counter |
| 8 | uint64 | Sample counter at the start of the last packet |
| 16 | uint64 | Missing packet count |
| 24 | uint64 | Total expected packet count |
| 32 | float32 array | Visibility payload in HDF5 axis order, excluding the integration axis |

Set `dada_db -b` to exactly `32 + 4 * product(shape)` bytes. For four FPGAs
and eight coarse channels the default shape is `[216, 820, 2, 2, 2]` (40
receiver slots). For one FPGA it is `[216, 55, 2, 2, 2]` (380,192 bytes
including the prefix). Starspin checks the size before publishing the header.
The final integration can cover fewer correlation blocks and still has the
same shape. Treat a zero-byte end-of-data marker as the end of the stream.

## Eight-channel antenna voltage recorder

Build the direct-to-disk diagnostic with
`cmake --build build --target record_voltages_4_8`. It accepts the four-FPGA
`starspin` host capture or PCAP replay arguments. For a live run, supply the
eight coarse channel selectors, the boot-matched delay file, and a new output
filename:

```sh
build/apps/record_voltages_4_8 -i 0,1,2,3 --capture-backend ibverbs \
  -c "$STATION_CONFIG" --stream-antenna-map "$STREAM_MAP" \
  -y "$BOOT_DELAYS" -f "$FIRST_COARSE" --obs-length 1000 \
  --direct-raw -v "$CAPTURE_DIR/fine-iq.hdf5"
```

The commissioning runner supplies the delay file, generating zero offsets
when omitted. The standalone binary still looks for `alveo_delays.json`
unless you pass `-y`. Use measured offsets for coherent work.

With `--direct-raw`, keep `fine-iq.raw` alongside `fine-iq.hdf5`. The HDF5
metadata file identifies `lambda-fine-raw-v1`, the stream map and calibration.
Its `raw_ticks` and `raw_streams` give the time and stream dimensions.
The raw file contains fixed-length blocks of `raw_block_bytes` bytes. Each
block contains `packet_time`, `arrived`, `iq`, `scale`, `fine_valid` and
`first_sample` in that order, in C order with little-endian numbers.
Each array starts at its `raw_offset_<field>` and ends with zero padding
to a 4096-byte boundary. Packet times and counters are uint64, flags uint8.
The shapes match one block of the datasets below. Use the commissioning
reader `starspin_voltage.open_raw` for a checked read-only NumPy mapping.
Direct writes require O_DIRECT support. Check `output_huge_pages=1` to
confirm huge pages for both CUDA-registered I/Q and scale buffer pairs.
Ordinary pinned pages are usable if huge pages are unavailable.

Omit `--direct-raw` for single-file HDF5 output. Streaming HDF5 writers use
`STARSPIN_HDF5_IO=auto` by default. A Linux build with HDF5 direct support
uses the direct driver on ext4 and XFS and buffered I/O elsewhere.
Use `buffered` or `direct` to force a driver. Direct mode fails if unavailable.
The choice is logged and has no effect on the HDF5 reader API.

The recorder applies packet scale factors, runs the 16-tap, 32-bin polyphase
filter on each coarse channel, and retains FFT-shifted bins 3–29. Eight coarse
channels yield 216 unique frequency centres at 28.935 kHz spacing. The filter
carries its 480-sample history across assembly blocks, preserving individual
antenna voltages for offline calibration and delay correction. With a stream
map, the file stores the connected raw inputs in hardware order; without one, it
stores all 80 polarization streams.

| Field | Interpretation |
| --- | --- |
| `iq` | Signed 8-bit I/Q indexed by block, coarse channel, fine time, saved stream, retained bin, and I/Q. |
| `scale` | Float32 factor indexed by block, coarse channel, group of 16 fine times, and saved stream. Multiply I and Q by this factor to recover channelized voltages in native units to the nearest quantization step. |
| `raw_stream_index` | Row index in `audit/forward_stream_mapping` giving the antenna, polarization, and source FPGA for each saved stream. Integer division by 20 gives the FPGA input index for the timing and validity arrays. |
| `frequency_hz`, `raw_fine_bin` | Frequency centres in coarse-major order and the 27 retained bin indices within each coarse channel. |
| `arrived`, `fine_valid` | Per-FPGA flags for raw packets and fine time samples. A fine voltage is valid only when its entire 512-sample filter window arrived with continuous counters and, for CODIF, continuous header times; invalid samples are zero. |
| `packet_time[..., 0]` | First sample counter from each received packet before delay correction. Add the within-packet time index for an individual sample counter. |
| `packet_time[..., 1]` | For CODIF, exact header time of the packet's first sample in integer nanoseconds since 2000-01-01 00:00:00 UTC (add `1080 * time_index` ns). Set to `UINT64_MAX` for legacy packets; both columns are `UINT64_MAX` for missing packets. |
| `first_sample` | Nominal first FPGA-input-0 counter of each assembled block. Use `packet_time` for measured times. |
| `packet_delay_samples`, `residual_delay_samples` | Whole-packet offset used during assembly and remaining sub-packet delay, in FPGA input order; their sum is the supplied delay. |

For fine time index `t`, use packet `t // 2` on the stream's FPGA. The
filter-window centre occurs at the packet start time plus
`(t % 2) * 34560 - 242460` ns (stored as attributes `fine_sample_interval_ns`
and `fine_centre_offset_ns`). The first 15 fine times after startup or a
discontinuity are invalid while filter history fills.

**UTC for legacy packets.** Legacy packets carry a sample counter without a UTC
epoch. To attach an external UTC reference from the same boot, pass
`--utc-anchor anchor.json` with integer fields `fpga_id`, `sample_count`, and
`unix_ns` (stored as `utc_anchor_json`). For the anchor FPGA, sample time in
Unix nanoseconds is `unix_ns + (counter - sample_count) * 1080` using signed
integer arithmetic. For another FPGA, first map its counter onto the anchor
FPGA's timeline by subtracting its configured delay and adding the anchor FPGA's
delay. Without a verified anchor, legacy recordings support relative timing
only; CODIF absolute accuracy depends on FPGA clock synchronization. Disk write
times never enter either calculation.

**Disk capacity and stalls.** Each saved polarization stream writes 12.5 MB/s of
fine-channel I/Q (900 MB/s for 36 dual-polarization antennas, or ~0.913 TB per
1,000 s including scales and flags; ~1.013 TB for all 80 streams, plus HDF5
overhead). One thread channelizes blocks in order so the fine filter retains
its history. A second thread writes the previous block to disk. Two reusable
output buffers hold I/Q and scales in pinned host memory (about 31 MiB total
for 72 streams). The writer saves packet times and arrival flags in one write
per dataset across all eight channels. It releases each assembly buffer after
committing that block.

The voltage recorder defaults to 64 host buffers, including two reserved for
assembly and handoff. At 256 packets per
block, the writer can hold 62 blocks, or about 1.10 s of signal from an empty
queue. The assembly buffers use about 1.28 GiB of pinned host memory. Set
`-DNR_VOLTAGE_PACKET_BUFFERS=N` at CMake configure time to change this count
for the voltage recorder alone. The minimum is four. Rebuild
`record_voltages_4_8` after changing it.

The log reports the current and peak number of outstanding blocks, including
those being channelized and written. The HDF5 attribute `writer_capacity`
gives the limit.
`MB/s` measures the payload committed from the start of the first block to
the end of the latest completed block. It includes time between blocks and
excludes the final file flush. At the default block size, a new block arrives
every 17.7 ms. Compare each stage's average with that interval. The stages
can overlap, so a single block can take longer than 17.7 ms from start to
commit while the recorder keeps up. A steadily growing queue means it is
falling behind.

| Log field | Meaning |
| --- | --- |
| `avg_channelize_ms`, `max_channelize_ms` | GPU channelization including transfers. |
| `avg_output_ms`, `max_output_ms` | All output work per block through updating `blocks_written`. |
| `avg_iq_ms` | Portion of the output time spent writing I/Q. |
| `max_block_ms` | Longest time from preparing the packet flags to committing that block, including any wait for the previous write. |
| `overlap_blocks` | Number of committed blocks whose channelization ran during the previous block's output. This can stay low when both stages finish before the next block arrives. |

**Reading interrupted recordings.** Read only block indices below
`blocks_written`. The recorder writes each I/Q chunk in full and disables
HDF5 fill for `iq`. A failed write can leave an extra block with undefined
values at the end of the dataset. Within committed blocks, invalid samples
are still explicitly zeroed.

On queue exhaustion, the recorder stops accepting new blocks, drains accepted
blocks in order once I/O resumes, and exits nonzero (as it also does on write
errors). A normal close sets
`finished=1`, whereas queue overflow leaves `finished=0` and sets
`writer_overflow=1`. Inspect `fine_valid` even after a normal close because
network packet loss can occur during clean shutdown.
