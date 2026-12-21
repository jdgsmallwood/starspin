# LAMBDA pipeline architecture

Update the relevant diagram in the same change whenever a pipeline's stages,
buffer shapes, or component relationships change.

## 1. Top-level data flow

```mermaid
flowchart LR
    subgraph capture["Packet capture (src/spatial.cpp, libibverbs.hpp)"]
        UDP["KernelSocketPacketCapture"]
        PCAP["PCAPPacketCapture /<br/>PCAPMultiFPGAPacketCapture"]
        IBV["LibibverbsPacketCapture"]
    end

    subgraph reassembly["ProcessorState&lt;T&gt; (spatial.hpp)"]
        RING["Multi-buffered ring buffer"]
        MISS["Missing-packet tracking"]
        ALIGN["FPGA-to-FPGA delay alignment"]
    end

    subgraph gpu["GPUPipeline&lt;T&gt; (one Lambda*Pipeline variant)"]
        INGEST["int8 → __half<br/>scale + gain"]
        CORR["Correlate (TCC)"]
        BEAM["Beamform (ccglib GEMM)"]
        EIG["Eigendecompose (cuSOLVER)<br/>RFI mitigation"]
        FFT["Spectra / bandpass (cuFFT)"]
    end

    subgraph output["Output writers (output.hpp, writers.hpp)"]
        HDF5["HDF5Beam/Visibilities/FFT/<br/>Eigen/ProjectionEigenWriter"]
        PSRDADA["PSRDADA ring (direct in pulsar pipeline)"]
        REDIS["RedisEigendata/BeamFFTWriter"]
    end

    UDP --> RING
    PCAP --> RING
    IBV --> RING
    RING --> MISS --> ALIGN --> INGEST
    INGEST --> CORR --> EIG
    INGEST --> BEAM
    EIG --> BEAM
    BEAM --> FFT
    CORR --> HDF5
    EIG --> HDF5
    BEAM --> PSRDADA
    BEAM --> REDIS
    FFT --> REDIS
```

`ProcessorStateBase::release_buffer()` hands a completed ring-buffer slot back
from a `GPUPipeline` once the GPU finishes reading it so `ProcessorState` can
reuse that slot for incoming packets.

### Observing-run lifetime

The observing applications use `ObservingRun` (`include/spatial/observing_run.hpp`)
after constructing their pipeline and capture objects. It publishes the live
producer count before arming captures, starts writers before packet threads, and
owns the capture threads through shutdown. PCAP replay runs in sequential
producer mode. Calling `stop()` joins packet threads; `finish()` waits for GPU
work, dumps remaining visibilities, waits for asynchronous output transfers, and
stops writers. Scope exit runs the same cleanup if an application exits early.

```mermaid
flowchart LR
    PREP[Publish producer count] --> ARM[Arm capture]
    ARM --> WRITERS[Start writers]
    WRITERS --> THREADS[Start packet threads]
    THREADS --> STOP[Stop and join packet threads]
    STOP --> GPU[Wait for GPU and dump visibilities]
    GPU --> DRAIN[Wait for transfers and stop writers]
```

### GPU resource and graph ownership

Per-buffer `PipelineResources` structs in the baseline, `starspin`, adaptive,
beam spectra, projection, and pulsar pipelines are noncopyable and nonmovable.
Holding them in a `std::deque` constructs each buffer at a stable address.
`ManagedCufftPlan` similarly owns a noncopyable, nonmovable cuFFT handle.

In `AdaptiveBeamPipeline`, native fine-channelized processing configures TCC
with the active receiver count, sizes its beam input buffer to the retained fine
channels, and sizes coarse filter matrices to the coarse decomposition channels.
Weights-only mode skips covariance, eigendecomposition, and spatial-filter
allocations as well as solver and projection-GEMM handles.

`capture_cuda_graph` (`include/spatial/cuda_graph.hpp`) encapsulates CUDA graph
recording, instantiation, and failed-capture cleanup for pipelines that use
graphs. If recording fails, it ends stream capture cleanly so the stream falls
back to eager execution.

### Output transfers and steering setup

Pipelines use `include/spatial/output_transfer.hpp` to copy contiguous beam,
FFT, visibility, and eigenmode outputs asynchronously on the pipeline's CUDA
stream. A rejected writer reservation skips the copy. Accepted transfers enqueue
one host callback that marks the output block complete after all copies finish
(eigenvalues and eigenvectors share a single completion callback). Arrival flags
are copied before ingest can release the input buffer; adaptive eigenmode counts
complete on their own callback so beam publication waits for both payload and
counts.

```mermaid
flowchart LR
    RESERVE[Reserve writer block] --> VALID{Writer attached?}
    VALID -->|No| SKIP[Skip transfer]
    VALID -->|Yes| COPY[Enqueue GPU to host copies]
    COPY --> CALLBACK[Notify output after copies finish]
    CALLBACK --> READY{All block inputs ready?}
    ARRIVALS[Arrival flags copied before input release] --> READY
    COUNTS[Adaptive counts complete separately] --> READY
    READY -->|Yes| WRITE[Writer publishes block]
```

`make_beam_steering` (`include/spatial/beam_steering.hpp`) constructs
`BeamSteering<T>` for observing, beamformed bandpass, adaptive bandpass, and
pulsar folding applications. It loads steering gains only for tracked,
calibrated beams, selecting the coarse or fine gain loader and receiver order
required by the caller. `BeamSteering` owns an immutable calibration snapshot
copied at construction so moving it into a pipeline keeps the gains valid.

### Disk output and buffer ownership

`BufferedOutput` sends GPU transfers into slots owned by each writer's
fixed-size ring. The HDF5 beam, visibility, FFT, beam FFT, eigenvalue
and projection writers request transparent huge pages for the ring in
`include/spatial/transfer_buffer.hpp`. The allocator first touches an aligned
mapping before registering it with CUDA. If the mapping or registration
fails it uses CUDA-allocated pinned memory. The kernel can also back an
advised mapping with regular pages. The allocation log reports the observed
backing at registration. Other writers keep ordinary CUDA pinning.
The writer drains ready slots before releasing the ring and its CUDA pins.

HDF5 file creation selects the driver through `stream_file_access`.
The default uses the HDF5 direct driver on Linux ext4 and XFS when built
with that driver. Set `STARSPIN_HDF5_IO=buffered` to disable it or
`STARSPIN_HDF5_IO=direct` to require it. This choice is independent of
host memory backing. A failed write stops the operation without recreating
the file.

The voltage recorder has a separate two-slot queue after the channelizer.
Each slot owns its pinned I/Q and scale buffers until the disk thread
finishes writing that block. With `--direct-raw` the six per-block arrays
go to a new sibling raw file via direct writes with 4 KiB padding. A
buffered HDF5 sidecar holds the layout, stream mapping, counters and audit.
The writer advances `blocks_written` after the last field and sets
`finished` only after syncing and closing the payload and checking for
errors. Without that option the native recorder keeps all datasets in HDF5.
See [voltage layout and completion checks](starspin-output.md#eight-channel-antenna-voltage-recorder).

### CPU worker handoff

`ProcessorState` splits each producer packet range across the coordinator thread
and its helper workers, waiting for active helpers before checking buffer
completion. Setting `ProcessorState::use_worker_mailboxes` selects a cache-line-
separated per-worker mailbox handoff instead of the default shared-counter
barrier. Workers publish completion generations after finishing their copies,
and an explicit exit flag coordinates shutdown.

`bench_processor --four-fpga` compares 32-channel, four-FPGA throughput with
four producers and three helpers (`--mailboxes` selects the mailbox handoff, and
`--profile-dispatch` separates residual barrier wait from coordinator copy work).

## 2. `LambdaConfig` — the shape contract

Every array type across ingest, GPU processing, and output derives from one
compile-time struct, `LambdaConfig<...>` (`include/spatial/packet_formats.hpp`),
parameterized by channel, FPGA, receiver, packet, beam, and fine-channel counts.
Applications instantiate a concrete `Config` from `NR_OBSERVING_*` CMake
definitions and pass it as a template parameter throughout `ProcessorState`,
`GPUPipeline`, and `Output`.

```mermaid
flowchart TD
    CFG["LambdaConfig&lt;NR_CHANNELS, NR_FPGA_SOURCES,<br/>NR_RECEIVERS, NR_PACKETS_FOR_CORRELATION,<br/>NR_BEAMS, NR_PADDED_RECEIVERS, ...&gt;"]
    CFG --> PKT["Packet types<br/>InputPacketSamplesType<br/>PacketScalesType"]
    CFG --> VIS["Visibilities<br/>EigenvalueOutputType<br/>EigenvectorOutputType"]
    CFG --> BEAMT["BeamOutputType"]
    CFG --> SPEC["FFTOutputType<br/>AntennaFFTOutputType"]
    PKT --> ProcessorState
    VIS --> LambdaGPUPipeline
    BEAMT --> LambdaGPUPipeline
    SPEC --> SPECTRA["Antenna/BeamformedSpectraPipeline"]
```

## 3. `Lambda*Pipeline` variants

All eight pipeline variants implement `GPUPipeline`
(`include/spatial/pipeline_base.hpp`) and share
`LambdaPipelineIngest<T>::ingest_and_scale` (`include/spatial/pipeline/common.hpp`)
as their initial scaling stage (except the fused raw-packet path used by
fine-channelized `starspin` and `AdaptiveBeamPipeline`).

All variants support pre-correlation fine channelization via `FineChannelizer<T>`
and the layout kernels in `include/spatial/spatial.cuh`, selected at compile
time with `if constexpr (T::NR_FINE_CHANNELS > 1)`. The edge-channel trim
(`NR_FINE_CHANNEL_EDGE_TRIM`, plus optional `NR_FINE_CHANNEL_LOWER_EXTRA_TRIM`)
is applied uniformly by `channelizer_output_to_corr_input`,
`channelizer_output_to_col_maj_cons`, and `channelizer_output_to_antenna_power`.
When `NR_FINE_CHANNELS > 1`, `gpu-filter` provides the spectral resolution so
pipelines that run a whole-band post-beamform FFT at `NR_FINE_CHANNELS == 1`
omit that FFT. In `LambdaCorrBeamOnlyGPUPipeline`, the `NR_FINE_CHANNELS == 1`
branch uses fused single-kernel packet-to-correlator/beamformer kernels while
the `NR_FINE_CHANNELS > 1` branch runs the full alignment and channelizer stage.

| Pipeline | Purpose | Correlates? | Beamforms? | Eigendecomposes? | Spectral output |
| --- | --- | --- | --- | --- | --- |
| `LambdaGPUPipeline` | Baseline correlate, eigendecompose, and beamform | Yes | Yes | Yes | Fine channels when `NR_FINE_CHANNELS > 1`; whole-band FFT when `== 1` |
| `LambdaAntennaSpectraPipeline` | Per-antenna power spectra | No | No | No | Fine-channel power when `> 1`; whole-band FFT when `== 1` |
| `LambdaBeamformedSpectraPipeline` | Beamformed spectra | No | Yes | No | Fine-channel or whole-band spectra |
| `LambdaAdaptiveBeamformedSpectraPipeline` / `AdaptiveBeamPipeline` | RFI-mitigated beamforming via eigen-projection | Yes (except weights-only) | Yes (unfiltered + filtered) | Yes (except weights-only) | Fine channels when `> 1`; whole-band FFT when `== 1` |
| `LambdaCorrBeamOnlyGPUPipeline` | Benchmark correlation and beamforming | Yes | Yes | No | Fine channels when `> 1`; fused fast path when `== 1` |
| `LambdaProjectionPipeline` | Accumulates RFI projection matrices | Yes | No | Yes | Offline only |
| `LambdaPulsarFoldPipeline` | Beamformed voltage or detected intensity to PSRDADA | In RFI-mitigate mode | Yes | In RFI-mitigate mode | External folding via DSPSR |
| `LambdaStarspinPipeline` | Correlation-only visibility pipeline | Yes | No | No | Fine channels when `> 1`; coarse channels when `== 1` |

## 4. `LambdaGPUPipeline` stage detail

`LambdaGPUPipeline` runs correlation, eigendecomposition, beamforming, and
visibility accumulation. Three stages are captured as CUDA graphs (`graph_align`,
`graph_pre_corr`, `graph_post`) unless `SPATIAL_DISABLE_CUDA_GRAPH` is set;
cuSOLVER runs eagerly because its host bookkeeping executes per call.

When `NR_FINE_CHANNELS == 1`, `aligned_to_corr_input` feeds `samples_reordered`
directly into TCC (with optional `apply_fine_delay_correction`), and a whole-band
cuFFT follows beamforming. When `NR_FINE_CHANNELS > 1`, `FineChannelizer`
subdivides each coarse channel before correlation, widening `NR_CHANNELS` to
`NR_FPGA_CHANNELS * NR_EFFECTIVE_FINE_CHANNELS`, and the post-beamforming FFT is
omitted.

```mermaid
flowchart TD
    A["ingest_and_scale<br/>(int8 → __half, scale, gain)"] --> B

    subgraph graph_align["enqueue_alignment (graph_align)"]
        B["packetToPreAlign permutation"] --> C["apply_delays<br/>(per-FPGA integer delay)"]
        C --> D["reorder_streams<br/>(canonical receiver/pol order)"]
    end

    D --> E{"NR_FINE_CHANNELS > 1?"}
    E -- no --> E1{"has_fine_delays?"}
    E1 -- yes --> F["apply_fine_delay_correction<br/>scatter → FFT → phase-mult → IFFT → gather"]
    E1 -- no --> G
    F --> G

    subgraph graph_pre_corr["enqueue_pre_corr (graph_pre_corr)"]
        G["aligned_to_corr_input"] --> H["TCC correlator.launchAsync"]
        E -- yes --> CH1["reorder_to_filter_input<br/>(__half → contiguous float2 per coarse channel)"]
        CH1 --> CH2["FineChannelizer::launchAsync<br/>(shared gpu-filter Filter)"]
        CH2 --> CH3["channelizer_output_to_corr_input<br/>(gather connected receivers into TCC input)"]
        CH3 --> H
        H --> I["corr_to_trimmed"]
        I --> J["visCorrToDecomp permutation"]
        J --> K["unpack_triangular_baseline_batch"]
    end

    K --> L["cusolverDnXsyevBatched<br/>(eigendecomposition, eager)"]

    subgraph graph_post["enqueue_post_eigen (graph_post)"]
        L --> M["accumulate_visibilities"]
        H --> N["corr_input_to_col_maj_cons<br/>(reads correlator_input so beamforming sees fine channels)"]
        N --> O["ccglib GEMM (beamforming)"]
        O --> P["beam_ccglib_to_half_output"]
        P --> Q{"NR_FINE_CHANNELS > 1?"}
    end

    Q -- no --> R["cufftXtExec (whole-band FFT)"]
    R --> S["detect_and_downsample_fft"]
    Q -- yes --> V2["omitted: fine channels provide spectral resolution"]

    M --> T["Visibilities → HDF5 / eigen output"]
    S --> U["Spectra → Redis"]
    O --> V["Beams → HDF5"]
```

## 5. External library dependencies

```mermaid
flowchart LR
    spatial["spatial (static lib, src/)"] --> tcc["tcc<br/>(Tensor-Core Correlator, NVRTC JIT)"]
    spatial --> ccglib["ccglib<br/>(GEMM for beamforming)"]
    spatial --> cutensor["cuTENSOR<br/>(axis permutations)"]
    spatial --> cusolver["cuSOLVER<br/>(eigendecomposition)"]
    spatial --> cufft["cuFFT<br/>(whole-band spectra when NR_FINE_CHANNELS==1)"]
    spatial --> filter["filter<br/>(ASTRON gpu-filter PFB, NVRTC JIT)"]
    spatial --> hdf5["HighFive / HDF5"]
    spatial --> casacore["CasaCore (measures for pointing.cpp)"]
    tcc --> cudawrappers["cudawrappers<br/>(cu:: device/stream wrappers)"]
    ccglib --> cudawrappers
    filter --> cudawrappers
    filter --> cufftdx["cuFFTDx / mathdx<br/>(device-side FFT)"]
    filter --> boost["Boost::multi_array<br/>(host-side FIR tap design)"]
    apps["apps/* binaries"] --> spatial
    apps --> psrdada["PSRDADA (ring buffers)"]
    apps --> redis["redis-plus-plus"]
```

## 6. How `gpu-filter` fuses FIR + FFT into one NVRTC kernel

ASTRON's `gpu-filter` (CMake target `filter`) implements a polyphase filterbank
(PFB): a per-tap FIR filter followed by an FFT. Because a PFB performs few
multiply-adds per input sample, it is memory-bandwidth-bound. Running FIR
filtering, cuFFT, and output corrections as three separate kernels would read
and write global memory three times per sample.

`gpu-filter` instead fuses all three stages into a single kernel launch
(`filterAndCorrect` in `libfilter/kernel/FilterAndCorrect.cu`), keeping
intermediate data in shared memory and registers:

```mermaid
flowchart LR
    subgraph filterAndCorrect["one kernel launch: filterAndCorrect"]
        direction LR
        GMEM_IN["global memory<br/>(raw input samples)"] --> S1
        S1["1. readInputAndDoFIRfiltering<br/>per-tap FIR convolution"] -->|"shared memory<br/>(fft_data)"| S2
        S2["2. doFFT<br/>cuFFTDx, operates in place<br/>on shared memory"] -->|"shared memory"| S3
        S3["3. doCorrectionsTransposeAndWriteOutput<br/>FFT-shift, bandpass weights,<br/>delay/phase correction"] --> GMEM_OUT
        GMEM_OUT["global memory<br/>(channelized output)"]
    end
```

1. `readInputAndDoFIRfiltering` reads raw input samples from global memory,
   applies the forward-looking FIR convolution across ticks `[T, T + NR_TAPS - 1]`,
   and writes the result into shared memory (`fft_data`). The extra `NR_TAPS - 1`
   samples reserved by `Filter::InputType` are trailing look-ahead zero-padding
   at the end of each block.
2. `doFFT` executes the FFT in place on shared memory using NVIDIA **cuFFTDx**,
   a header-only template library that the compiler inlines directly into
   `filterAndCorrect`.
3. `doCorrectionsTransposeAndWriteOutput` applies FFT-shift, bandpass weights,
   and optional delay correction, writing the final channelized samples once to
   global memory.

### Runtime NVRTC specialization and launch constraints

- **NVRTC compilation**: `FFT_SIZE`, `NR_RECEIVERS`, `NR_TIMES_PER_ITERATION`,
  and sample formats are set by `LambdaConfig` at application build time, so
  `Filter`'s constructor compiles the embedded `FilterAndCorrect.cu` source once
  via NVRTC with those dimensions passed as `-D` macros. `FineChannelizer<T>`
  constructs one shared `Filter` instance and reuses it across coarse channels.
- **Numeric `sm_70+` architecture**: `gpu-filter`'s `CMakeLists.txt` compares
  `CMAKE_CUDA_ARCHITECTURES` numerically against `70` (cuFFTDx requires Volta or
  newer). Pass a numeric value such as `-DCMAKE_CUDA_ARCHITECTURES=89` or `80`
  at configure time rather than `native`.
- **`cu::Stream` launch overload**: `FineChannelizer::launchAsync` calls
  `Filter::launchAsync` through the `cu::Stream` overload with non-owning stream
  and device-memory wrappers, because the raw-pointer overload hung inside
  `cuLaunchKernel` during isolated testing.

### Library-specific gotchas

- **TCC**: Data points per block = `128 / NR_BITS_PER_COMPONENT` (16 for 8-bit,
  8 for fp16). `NR_POLARIZATIONS` must be 2.
- **ccglib**: The second GEMM operand must be column-major in its row and column
  dimensions only; batch and complex dimensions remain row-major.
- **cuTENSOR**: Assumes column-major modes; `src/tensor.cpp` reverses modes and
  extents so calling code works in row-major order. Keep mode labels scoped to
  the tensors actually read and written by each permutation.

## 7. `LambdaStarspinPipeline` stage detail

`LambdaStarspinPipeline` is the correlation-only visibility pipeline. When
`NR_FINE_CHANNELS > 1`, a fused kernel reads raw int8 packets, applies scales
and optional gains, aligns integer FPGA delays into canonical receiver order,
and writes the PFB input directly. When `NR_FINE_CHANNELS == 1`, it runs the
half-precision conversion and alignment stages directly into TCC.

Two stages (`graph_align` and `graph_corr`) are captured as CUDA graphs unless
`SPATIAL_DISABLE_CUDA_GRAPH` is set, followed by eager `accumulate_visibilities`.

```mermaid
flowchart TD
    A["ingest raw int8 samples and packet scales"] --> B

    subgraph graph_align["enqueue_alignment (graph_align)"]
        B["fused raw-to-PFB input<br/>(scale, gain, delay, canonical order, half rounding)"]
    end

    B --> E["active-receiver PFB input"]

    subgraph graph_corr["enqueue_corr (graph_corr)"]
        E --> CH2["FineChannelizer::launchAsync<br/>(one shared gpu-filter instance)"]
        CH2 --> CH3["channelizer_output_to_corr_input<br/>(gather retained fine channels)"]
        CH3 --> H["TCC correlator.launchAsync"]
    end

    H --> M["accumulate_visibilities (eager)"]
    M --> T["Visibilities → HDF5"]
```

Packet ingest retains all 40 FPGA receiver slots. In four-FPGA targets with at
least 40 coarse channels, the canonical stream map places four disconnected
slots last, so the fused preparation writes the first 36 connected receivers to
the PFB and TCC (666 packed baselines using a partial 32-receiver tile).
