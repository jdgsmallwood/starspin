#pragma once

template <typename T> class LambdaCorrBeamOnlyGPUPipeline : public GPUPipeline {
  static_assert((T::NR_PACKETS_FOR_CORRELATION * T::NR_TIME_STEPS_PER_PACKET) %
                        T::NR_FINE_CHANNELS ==
                    0,
                "NR_PACKETS_FOR_CORRELATION * NR_TIME_STEPS_PER_PACKET must "
                "divide evenly "
                "by NR_FINE_CHANNELS");

private:
  int num_buffers;
  std::vector<cudaStream_t> streams;

  // Fixed fp16 correlator block length (128 bits / 16 bits per half).
  static constexpr int NR_TIMES_PER_BLOCK = 128 / 16;

  static constexpr int NR_BLOCKS_FOR_CORRELATION =
      (T::NR_PACKETS_FOR_CORRELATION * T::NR_TIME_STEPS_PER_PACKET /
       T::NR_FINE_CHANNELS) /
      NR_TIMES_PER_BLOCK;
  static constexpr int NR_BASELINES =
      T::NR_PADDED_RECEIVERS * (T::NR_PADDED_RECEIVERS + 1) / 2;
  static constexpr int NR_UNPADDED_BASELINES =
      T::NR_RECEIVERS * (T::NR_RECEIVERS + 1) / 2;
  static constexpr int NR_TIME_STEPS_FOR_CORRELATION =
      T::NR_PACKETS_FOR_CORRELATION * T::NR_TIME_STEPS_PER_PACKET;
  static constexpr int NR_TIME_STEPS_PER_FINE_CHANNEL =
      T::NR_TIME_STEPS_PER_FINE_CHANNEL;
  static_assert(NR_TIME_STEPS_PER_FINE_CHANNEL ==
                NR_BLOCKS_FOR_CORRELATION * NR_TIMES_PER_BLOCK);
  static constexpr int COMPLEX = 2;
  const int NR_CORRELATED_BLOCKS_TO_ACCUMULATE;

  inline static const __half alpha = __float2half(1.0f);
  static constexpr float alpha_32 = 1.0f;

  using CorrelatorInput =
      __half[T::NR_CHANNELS][NR_BLOCKS_FOR_CORRELATION][T::NR_PADDED_RECEIVERS]
            [T::NR_POLARIZATIONS][NR_TIMES_PER_BLOCK][COMPLEX];

  using CorrelatorOutput =
      float[T::NR_CHANNELS][NR_BASELINES][T::NR_POLARIZATIONS]
           [T::NR_POLARIZATIONS][COMPLEX];

  using Visibilities =
      std::complex<float>[T::NR_CHANNELS][NR_BASELINES][T::NR_POLARIZATIONS]
                         [T::NR_POLARIZATIONS];

  using TrimmedVisibilities =
      std::complex<float>[T::NR_CHANNELS][NR_UNPADDED_BASELINES]
                         [T::NR_POLARIZATIONS][T::NR_POLARIZATIONS];

  using BeamformerInput =
      __half[T::NR_CHANNELS][NR_BLOCKS_FOR_CORRELATION][T::NR_PADDED_RECEIVERS]
            [T::NR_POLARIZATIONS][NR_TIMES_PER_BLOCK][COMPLEX];

  using BeamformerOutput =
      float[T::NR_CHANNELS][T::NR_POLARIZATIONS][T::NR_BEAMS]
           [NR_TIME_STEPS_PER_FINE_CHANNEL][COMPLEX];

  using HalfBeamformerOutput =
      __half[T::NR_CHANNELS][T::NR_POLARIZATIONS][T::NR_BEAMS]
            [NR_TIME_STEPS_PER_FINE_CHANNEL][COMPLEX];

  using BeamWeights = BeamWeightsT<T>;

  typename T::AntennaGains *d_gains;
  // a = unpadded baselines
  // b = block
  // c = channel
  // d = padded receivers
  // f = fpga
  // l = baseline
  // m = beam
  // n = receivers per packet
  // o = packets for correlation
  // p = polarization
  // q = second polarization
  // r = receiver
  // s = time consolidated <block x time>
  // t = times per block
  // u = time steps per packet
  // z = complex

  inline static const std::vector<int> modePacketRaw{'C', 'y', 'f', 'u',
                                                     'n', 'p', 'z'};
  inline static const std::vector<int> modePacketPreAlign{'f', 'y', 'u', 'C',
                                                          'n', 'p', 'z'};
  inline static const std::vector<int> modeWeightsInput{'c', 'p', 'm', 'r',
                                                        'z'};
  inline static const std::vector<int> modeWeightsCCGLIB{'c', 'p', 'z', 'm',
                                                         'r'};

  inline static const std::unordered_map<int, int64_t> extent = {
      {'a', NR_UNPADDED_BASELINES},
      {'b', NR_BLOCKS_FOR_CORRELATION},
      {'c', T::NR_CHANNELS},
      {'C', T::NR_FPGA_CHANNELS},
      {'d', T::NR_PADDED_RECEIVERS},
      {'f', T::NR_FPGA_SOURCES},
      {'l', NR_BASELINES},
      {'m', T::NR_BEAMS},
      {'n', T::NR_RECEIVERS_PER_PACKET},
      {'o', T::NR_PACKETS_FOR_CORRELATION},
      {'p', T::NR_POLARIZATIONS},
      {'q', T::NR_POLARIZATIONS},
      {'r', T::NR_RECEIVERS},
      {'s', NR_BLOCKS_FOR_CORRELATION *NR_TIMES_PER_BLOCK},
      {'t', NR_TIMES_PER_BLOCK},
      {'u', T::NR_TIME_STEPS_PER_PACKET},
      {'y', T::NR_PACKETS_FOR_CORRELATION + 2},
      {'z', 2},
  };

  CutensorSetup tensor_16;

  int current_buffer;
  std::atomic<int> num_correlation_units_integrated;

  std::vector<std::unique_ptr<ccglib::pipeline::Pipeline>> gemm_handles;

  tcc::Correlator correlator;

  std::vector<typename T::InputPacketSamplesType *> d_samples_entry;

  std::vector<typename T::HalfPacketSamplesType *> d_samples_half;
  std::vector<CorrelatorInput *> d_correlator_input;
  std::vector<CorrelatorOutput *> d_correlator_output;

  // NR_FINE_CHANNELS > 1 only: delay/reorder bridge (this benchmark pipeline
  // has no delay/reorder infrastructure of its own -- d_subpacket_delays stays
  // zeroed and d_stream_perm_recv/pol stay identity, existing purely to reuse
  // apply_delays_launch/reorder_streams_launch) plus the FineChannelizer<T>
  // input/output landing buffers.
  std::vector<typename T::HalfPacketSamplesType *> d_samples_pre_align;
  std::vector<typename T::HalfPacketAlignedSamplesType *> d_samples_aligned,
      d_samples_reordered;
  std::vector<typename FineChannelizer<T>::FilterInputType *>
      d_channelizer_input;
  std::vector<typename FineChannelizer<T>::FilterOutputType *>
      d_channelizer_output;
  int *d_subpacket_delays = nullptr;
  int *d_stream_perm_recv = nullptr;
  int *d_stream_perm_pol = nullptr;
  std::unique_ptr<FineChannelizer<T>> channelizer_;

  TrimmedVisibilities *d_visibilities_accumulator;

  // Captured replay of the static per-buffer permutation/correlator/gemm
  // sequence (see enqueue_main); a nullptr entry falls back to the eager
  // enqueue_main(i) call.
  std::vector<cudaGraphExec_t> graph_main;

  // Recorded on streams[i] right after enqueue_main's
  // accumulate_visibilities lands. dump_visibilities waits on all of these
  // before reading d_visibilities_accumulator, instead of a
  // cudaDeviceSynchronize().
  std::vector<cudaEvent_t> accumulate_done;

  // Recorded on streams[0] after dump_visibilities resets
  // d_visibilities_accumulator. Each buffer's enqueue_main waits on this
  // before its next accumulate_visibilities, so the reset can never race
  // with an in-flight accumulation -- without a cudaDeviceSynchronize().
  cudaEvent_t visibilities_reset_done = nullptr;

  std::vector<BeamformerOutput *> d_beamformer_output;
  std::vector<HalfBeamformerOutput *> d_beamformer_data_output_half;
  std::vector<__half *> d_samples_consolidated_col_maj, d_weights,
      d_weights_permuted;
  std::vector<typename T::PacketScalesType *> d_scales;

  BeamWeights *h_weights;
  BeamSteering<T> beam_steering_;

  uint64_t visibilities_start_seq_num = 0;
  bool visibilities_has_start_seq = false;
  static constexpr int visibilities_total_packets_per_block =
      T::NR_FPGA_CHANNELS * T::NR_PACKETS_FOR_CORRELATION * T::NR_FPGA_SOURCES;
  int visibilities_missing_packets = 0;

public:
  static constexpr size_t NR_BENCHMARKING_RUNS = 100;
  size_t benchmark_runs_done = 0;
  cudaEvent_t start_run[NR_BENCHMARKING_RUNS], stop_run[NR_BENCHMARKING_RUNS];
  void execute_pipeline(FinalPacketData *packet_data,
                        const bool dummy_run = false) override {
    if (!dummy_run) {
      if (!visibilities_has_start_seq) {
        visibilities_start_seq_num = packet_data->start_seq_id;
        visibilities_has_start_seq = true;
      }
      visibilities_missing_packets += packet_data->get_num_missing_packets();
    }

    beam_steering_.maybe_refresh_for_block(packet_data->start_seq_id,
                                           dummy_run);

    // Record GPU start event
    cudaEventRecord(start_run[benchmark_runs_done], streams[current_buffer]);

    const size_t block_num =
        output_ != nullptr && !dummy_run
            ? output_->register_beam_data_block_with_arrivals(*packet_data)
            : std::numeric_limits<size_t>::max();

    LambdaPipelineIngest<T>::ingest_and_scale(
        this->state_, packet_data, streams[current_buffer],
        streams[current_buffer], d_samples_entry[current_buffer],
        d_scales[current_buffer], d_gains, d_samples_half[current_buffer],
        dummy_run);

    // enqueue_main's first op (accumulate_visibilities) adds into
    // d_visibilities_accumulator. Wait for dump_visibilities' last reset of
    // that accumulator (on streams[0]) to land first -- a GPU-side wait,
    // not a host-blocking sync. No-op until the first dump happens.
    cudaStreamWaitEvent(streams[current_buffer], visibilities_reset_done, 0);

    // Static mid-pipeline section: a single graph launch replaces ~15
    // individual launches when capture succeeded at construction (see
    // enqueue_main / capture_cuda_graph).
    if (graph_main[current_buffer] != nullptr) {
      CUDA_CHECK(
          cudaGraphLaunch(graph_main[current_buffer], streams[current_buffer]));
    } else {
      enqueue_main(current_buffer);
    }

    // Lets dump_visibilities (on streams[0]) wait for this buffer's
    // accumulate_visibilities to land before reading
    // d_visibilities_accumulator, without a cudaDeviceSynchronize().
    cudaEventRecord(accumulate_done[current_buffer], streams[current_buffer]);

    cudaEventRecord(stop_run[benchmark_runs_done], streams[current_buffer]);

    // Output handling
    if (output_ != nullptr && !dummy_run) {
      submit_beam_output(output_, block_num,
                         d_beamformer_data_output_half[current_buffer],
                         sizeof(HalfBeamformerOutput), streams[current_buffer]);
      num_correlation_units_integrated += 1;
      if (num_correlation_units_integrated >=
          NR_CORRELATED_BLOCKS_TO_ACCUMULATE) {
        dump_visibilities();
      }
    }

    // Rotate buffer indices
    if (!dummy_run) {
      current_buffer = (current_buffer + 1) % num_buffers;
      benchmark_runs_done = (benchmark_runs_done + 1) % NR_BENCHMARKING_RUNS;
    }
  }

  // ---- Static mid-pipeline section -------------------------------------
  // Everything here operates on device pointers that are fixed for the
  // lifetime of buffer i, which is what allows it to be captured into a CUDA
  // graph (capture_cuda_graph) and replayed as a single launch instead of ~15
  // individual launches. Any op added here must use only per-buffer device
  // pointers -- no per-run host pointers -- to keep the capture valid.
  void enqueue_main(int i) {
    // NR_FINE_CHANNELS == 1 and > 1 take genuinely different code shapes here,
    // not just "same path, wider dimension" -- the disabled path below is
    // today's fused single-kernel fast path
    // (packet_to_corr_input/packet_to_col_maj_cons go straight from raw packet
    // layout to their destination, benchmarking today's steady-state
    // kernel-launch overhead unchanged), while the channelized path
    // reconstructs the delay/reorder -> channelize -> correlate -> beamform
    // sequence every other pipeline uses (this benchmark never had
    // delay/reorder infrastructure of its own, so
    // d_subpacket_delays/d_stream_perm_recv/pol below are inert identity
    // bridges, not new benchmark semantics).
    if constexpr (T::NR_FINE_CHANNELS > 1) {
      tensor_16.runPermutation("packetToPreAlign", alpha,
                               (__half *)d_samples_half[i],
                               (__half *)d_samples_pre_align[i], streams[i]);

      apply_delays_launch(
          (__half *)d_samples_pre_align[i], (__half *)d_samples_aligned[i],
          d_subpacket_delays, T::NR_RECEIVERS_PER_PACKET, T::NR_FPGA_SOURCES,
          T::NR_PACKETS_FOR_CORRELATION, T::NR_POLARIZATIONS,
          T::NR_FPGA_CHANNELS, T::NR_TIME_STEPS_PER_PACKET, streams[i]);

      reorder_streams_launch<T::NR_FPGA_SOURCES, T::NR_PACKETS_FOR_CORRELATION,
                             T::NR_TIME_STEPS_PER_PACKET, T::NR_FPGA_CHANNELS,
                             T::NR_RECEIVERS_PER_PACKET, T::NR_POLARIZATIONS>(
          (__half *)d_samples_aligned[i], (__half *)d_samples_reordered[i],
          d_stream_perm_recv, d_stream_perm_pol, streams[i]);

      reorder_to_filter_input<T::NR_FPGA_CHANNELS, T::NR_POLARIZATIONS,
                              T::NR_RECEIVERS, T::NR_RECEIVERS_PER_PACKET,
                              T::NR_TIME_STEPS_PER_PACKET,
                              T::NR_PACKETS_FOR_CORRELATION,
                              FineChannelizer<T>::NR_TAPS, T::NR_FINE_CHANNELS>(
          (__half *)d_samples_reordered[i], (float2 *)d_channelizer_input[i],
          streams[i]);

      channelizer_->launchAsync(streams[i], d_channelizer_input[i],
                                d_channelizer_output[i]);

      channelizer_output_to_corr_input<
          T::NR_FPGA_CHANNELS, T::NR_FINE_CHANNELS,
          T::NR_FINE_CHANNEL_EDGE_TRIM, T::NR_POLARIZATIONS, T::NR_RECEIVERS,
          T::NR_PADDED_RECEIVERS, NR_BLOCKS_FOR_CORRELATION,
          NR_TIMES_PER_BLOCK>((const __half2 *)d_channelizer_output[i],
                              (__half *)d_correlator_input[i], streams[i],
                              channelizer_->deripple_gains());
    } else {
      packet_to_corr_input<T::NR_CHANNELS, T::NR_POLARIZATIONS, T::NR_RECEIVERS,
                           T::NR_RECEIVERS_PER_PACKET,
                           T::NR_TIME_STEPS_PER_PACKET,
                           T::NR_PACKETS_FOR_CORRELATION,
                           T::NR_PADDED_RECEIVERS, NR_TIMES_PER_BLOCK>(
          (__half *)d_samples_half[i], (__half *)d_correlator_input[i],
          streams[i]);
    }

    correlator.launchAsync((CUstream)streams[i],
                           (CUdeviceptr)d_correlator_output[i],
                           (CUdeviceptr)d_correlator_input[i]);

    // Fused: visCorrToBaseline + D2D trim + visBaselineTrimmedToTrimmed +
    // accumulate_visibilities in one kernel pass (no intermediate buffers).
    accumulate_visibilities_from_corr(
        (float *)d_correlator_output[i], (float *)d_visibilities_accumulator,
        T::NR_CHANNELS, NR_BASELINES, NR_UNPADDED_BASELINES,
        T::NR_POLARIZATIONS * T::NR_POLARIZATIONS * COMPLEX, streams[i]);

    if constexpr (T::NR_FINE_CHANNELS > 1) {
      corr_input_to_col_maj_cons<T::NR_CHANNELS, T::NR_POLARIZATIONS,
                                 T::NR_RECEIVERS, T::NR_RECEIVERS_PER_PACKET,
                                 T::NR_PADDED_RECEIVERS,
                                 NR_BLOCKS_FOR_CORRELATION, NR_TIMES_PER_BLOCK>(
          (const __half *)d_correlator_input[i],
          (__half *)d_samples_consolidated_col_maj[i], streams[i]);
    } else {
      packet_to_col_maj_cons<T::NR_CHANNELS, T::NR_POLARIZATIONS,
                             T::NR_RECEIVERS, T::NR_RECEIVERS_PER_PACKET,
                             T::NR_TIME_STEPS_PER_PACKET,
                             T::NR_PACKETS_FOR_CORRELATION>(
          (__half *)d_samples_half[i],
          (__half *)d_samples_consolidated_col_maj[i], streams[i]);
    }

    tensor_16.runPermutation("weightsInputToCCGLIB", alpha,
                             (__half *)d_weights[i],
                             (__half *)d_weights_permuted[i], streams[i]);
    (*gemm_handles[i])
        .Run((CUdeviceptr)d_weights_permuted[i],
             (CUdeviceptr)d_samples_consolidated_col_maj[i],
             (CUdeviceptr)d_beamformer_output[i]);

    beam_ccglib_to_half_output<T::NR_CHANNELS, T::NR_POLARIZATIONS, T::NR_BEAMS,
                               NR_TIME_STEPS_PER_FINE_CHANNEL>(
        (float *)d_beamformer_output[i],
        (__half *)d_beamformer_data_output_half[i], streams[i]);
  }

  LambdaCorrBeamOnlyGPUPipeline(
      const int num_buffers, BeamWeightsT<T> *h_weights,
      BeamSteering<T> beam_steering,
      int nr_blocks_to_accumulate = T::NR_CORRELATED_BLOCKS_TO_ACCUMULATE)

      : num_buffers(num_buffers),
        NR_CORRELATED_BLOCKS_TO_ACCUMULATE(nr_blocks_to_accumulate),
        h_weights(h_weights), beam_steering_(std::move(beam_steering)),

        correlator(cu::Device(0), tcc::Format::fp16, T::NR_PADDED_RECEIVERS,
                   T::NR_CHANNELS,
                   NR_BLOCKS_FOR_CORRELATION * NR_TIMES_PER_BLOCK,
                   T::NR_POLARIZATIONS, std::nullopt,
                   T::NR_PADDED_RECEIVERS_PER_BLOCK, TCC_THREAD_BLOCKS_PER_SM),

        tensor_16(extent, CUTENSOR_R_16F, 128)

  {
    std::cout << "Correlator instantiated with NR_CHANNELS: " << T::NR_CHANNELS
              << ", NR_RECEIVERS: " << T::NR_PADDED_RECEIVERS
              << ", NR_POLARIZATIONS: " << T::NR_POLARIZATIONS
              << ", NR_SAMPLES_PER_CHANNEL: "
              << NR_BLOCKS_FOR_CORRELATION * NR_TIMES_PER_BLOCK
              << ", NR_TIMES_PER_BLOCK: " << NR_TIMES_PER_BLOCK
              << ", NR_BLOCKS_FOR_CORRELATION: " << NR_BLOCKS_FOR_CORRELATION
              << ", NR_RECEIVERS_PER_BLOCK: "
              << T::NR_PADDED_RECEIVERS_PER_BLOCK << std::endl;

    streams.resize(2 * num_buffers);
    d_weights.resize(num_buffers);
    d_weights_permuted.resize(num_buffers);
    d_samples_entry.resize(num_buffers);
    d_scales.resize(num_buffers);
    d_samples_half.resize(num_buffers);
    d_samples_consolidated_col_maj.resize(num_buffers);
    d_correlator_input.resize(num_buffers);
    d_correlator_output.resize(num_buffers);
    d_beamformer_output.resize(num_buffers);
    d_beamformer_data_output_half.resize(num_buffers);
    d_samples_pre_align.resize(num_buffers);
    d_samples_aligned.resize(num_buffers);
    d_samples_reordered.resize(num_buffers);
    d_channelizer_input.resize(num_buffers);
    d_channelizer_output.resize(num_buffers);
    CUDA_CHECK(cudaMalloc((void **)&d_gains, sizeof(typename T::AntennaGains)));
    auto default_gains = get_default_gains<T::NR_FPGA_CHANNELS, T::NR_RECEIVERS,
                                           T::NR_POLARIZATIONS>();
    CUDA_CHECK(cudaMemcpy(d_gains, default_gains.data(),
                          sizeof(typename T::AntennaGains), cudaMemcpyDefault));

    for (auto i = 0; i < num_buffers; ++i) {
      CUDA_CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
      CUDA_CHECK(cudaStreamCreateWithFlags(&streams[num_buffers + i],
                                           cudaStreamNonBlocking));
      CUDA_CHECK(cudaMalloc((void **)&d_samples_entry[i],
                            sizeof(typename T::InputPacketSamplesType)));
      CUDA_CHECK(cudaMalloc((void **)&d_samples_half[i],
                            sizeof(typename T::HalfPacketSamplesType)));
      CUDA_CHECK(cudaMalloc((void **)&d_samples_consolidated_col_maj[i],
                            sizeof(typename T::HalfPacketSamplesType)));
      CUDA_CHECK(cudaMalloc((void **)&d_scales[i],
                            sizeof(typename T::PacketScalesType)));
      CUDA_CHECK(cudaMalloc((void **)&d_weights[i], sizeof(BeamWeights)));
      CUDA_CHECK(
          cudaMalloc((void **)&d_weights_permuted[i], sizeof(BeamWeights)));
      CUDA_CHECK(
          cudaMalloc((void **)&d_correlator_input[i], sizeof(CorrelatorInput)));
      CUDA_CHECK(cudaMemset(d_correlator_input[i], 0, sizeof(CorrelatorInput)));
      CUDA_CHECK(cudaMalloc((void **)&d_correlator_output[i],
                            sizeof(CorrelatorOutput)));
      CUDA_CHECK(cudaMalloc((void **)&d_beamformer_output[i],
                            sizeof(BeamformerOutput)));
      CUDA_CHECK(cudaMalloc((void **)&d_beamformer_data_output_half[i],
                            sizeof(HalfBeamformerOutput)));
      CUDA_CHECK(cudaMalloc((void **)&d_samples_pre_align[i],
                            sizeof(typename T::HalfPacketSamplesType)));
      CUDA_CHECK(cudaMalloc((void **)&d_samples_aligned[i],
                            sizeof(typename T::HalfPacketAlignedSamplesType)));
      CUDA_CHECK(cudaMalloc((void **)&d_samples_reordered[i],
                            sizeof(typename T::HalfPacketAlignedSamplesType)));
      CUDA_CHECK(
          cudaMalloc((void **)&d_channelizer_input[i],
                     sizeof(typename FineChannelizer<T>::FilterInputType)));
      CUDA_CHECK(
          cudaMalloc((void **)&d_channelizer_output[i],
                     sizeof(typename FineChannelizer<T>::FilterOutputType)));
    }

    CUDA_CHECK(cudaMalloc((void **)&d_subpacket_delays,
                          sizeof(int) * T::NR_FPGA_SOURCES));
    CUDA_CHECK(
        cudaMemset(d_subpacket_delays, 0, sizeof(int) * T::NR_FPGA_SOURCES));
    {
      constexpr int NR_RECVS = T::NR_FPGA_SOURCES * T::NR_RECEIVERS_PER_PACKET;
      constexpr int NR_PERM = NR_RECVS * (int)T::NR_POLARIZATIONS;
      CUDA_CHECK(
          cudaMalloc((void **)&d_stream_perm_recv, sizeof(int) * NR_PERM));
      CUDA_CHECK(
          cudaMalloc((void **)&d_stream_perm_pol, sizeof(int) * NR_PERM));
      std::vector<int> identity_recv(NR_PERM), identity_pol(NR_PERM);
      for (int r = 0; r < NR_RECVS; ++r)
        for (int p = 0; p < (int)T::NR_POLARIZATIONS; ++p) {
          identity_recv[r * T::NR_POLARIZATIONS + p] = r;
          identity_pol[r * T::NR_POLARIZATIONS + p] = p;
        }
      CUDA_CHECK(cudaMemcpy(d_stream_perm_recv, identity_recv.data(),
                            sizeof(int) * NR_PERM, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_stream_perm_pol, identity_pol.data(),
                            sizeof(int) * NR_PERM, cudaMemcpyHostToDevice));
    }
    if constexpr (T::NR_FINE_CHANNELS > 1) {
      CUdevice cu_device_for_channelizer;
      cuDeviceGet(&cu_device_for_channelizer, 0);
      channelizer_ =
          std::make_unique<FineChannelizer<T>>(cu_device_for_channelizer);
    }

    CUDA_CHECK(cudaMalloc((void **)&d_visibilities_accumulator,
                          sizeof(TrimmedVisibilities)));
    CUDA_CHECK(
        cudaMemset(d_visibilities_accumulator, 0, sizeof(TrimmedVisibilities)));
    CUDA_CHECK(cudaEventCreateWithFlags(&visibilities_reset_done,
                                        cudaEventDisableTiming));
    graph_main.assign(num_buffers, nullptr);
    accumulate_done.resize(num_buffers);
    for (auto i = 0; i < num_buffers; ++i) {
      CUDA_CHECK(cudaEventCreateWithFlags(&accumulate_done[i],
                                          cudaEventDisableTiming));
    }
    num_correlation_units_integrated = 0;
    current_buffer = 0;
    CUdevice cu_device;
    cuDeviceGet(&cu_device, 0);

    const std::complex<float> alpha_ccglib = {1, 0};
    const std::complex<float> beta_ccglib = {0, 0};
    //    tcc::Format inputFormat = tcc::Format::fp16;
    for (auto i = 0; i < num_buffers; ++i) {
      gemm_handles.emplace_back(std::make_unique<ccglib::pipeline::Pipeline>(
          T::NR_CHANNELS * T::NR_POLARIZATIONS, T::NR_BEAMS,
          NR_TIMES_PER_BLOCK * NR_BLOCKS_FOR_CORRELATION, T::NR_RECEIVERS,
          cu_device, streams[i], ccglib::complex_planar, ccglib::complex_planar,
          ccglib::mma::row_major, ccglib::mma::col_major,
          ccglib::mma::row_major, ccglib::ValueType::float16,
          ccglib::ValueType::float32, ccglib::mma::opt, alpha_ccglib,
          beta_ccglib));
    }

    DEBUG_LOG("Copying weights...");
    for (auto i = 0; i < num_buffers; ++i) {
      cudaMemcpy(d_weights[i], h_weights, sizeof(BeamWeights),
                 cudaMemcpyDefault);
      // d_weights[i] is a __half* but is allocated and copied against
      // sizeof(BeamWeights) (above), exactly like every other pipeline's
      // b.weights -- the reinterpret_cast mirrors that existing convention.
      // Registered before the warmup run below, so the first (always-overdue)
      // maybe_refresh() steers every buffer in one shot.
      beam_steering_.register_buffer(
          reinterpret_cast<BeamWeights *>(d_weights[i]), streams[i]);
    }
    for (auto i = 0; i < NR_BENCHMARKING_RUNS; ++i) {
      cudaEventCreate(&start_run[i]);
      cudaEventCreate(&stop_run[i]);
    }

    cudaDeviceSynchronize();
    tensor_16.addTensor(modePacketRaw, "packetRaw");
    tensor_16.addTensor(modePacketPreAlign, "prealign");
    tensor_16.addTensor(modeWeightsInput, "weightsInput");
    tensor_16.addTensor(modeWeightsCCGLIB, "weightsCCGLIB");

    tensor_16.addPermutation("packetRaw", "prealign", CUTENSOR_COMPUTE_DESC_16F,
                             "packetToPreAlign");
    tensor_16.addPermutation("weightsInput", "weightsCCGLIB",
                             CUTENSOR_COMPUTE_DESC_16F, "weightsInputToCCGLIB");

    // Warm up the pipeline *before* attempting graph capture. This is the
    // first-ever call to most cuTENSOR permutations, the TCC correlator, and
    // the ccglib GEMM. Each of these libraries may do one-time lazy
    // initialization on first use -- NVRTC JIT compilation, module loading,
    // on-disk JIT-cache writes -- which is not safe to perform while
    // cudaStreamBeginCapture is active (can hang or segfault, especially
    // with a cold cache). Running this eagerly first ensures capture below
    // only ever records already-loaded kernels. Because everything is
    // zeroed it should have negligible effect on output.
    typename T::PacketFinalDataType warmup_packet;
    std::memset(warmup_packet.samples, 0,
                warmup_packet.get_samples_elements_size());
    std::memset(warmup_packet.scales, 0,
                warmup_packet.get_scales_element_size());
    std::memset(warmup_packet.arrivals, 0, warmup_packet.get_arrivals_size());
    execute_pipeline(&warmup_packet, true);
    cudaDeviceSynchronize();

    // Capture the static mid-pipeline section of each buffer into a CUDA
    // graph (~15 launches collapse into 1 per run). Any failure falls back
    // to eager execution for all buffers -- functionally identical, just
    // more launch overhead. SPATIAL_DISABLE_CUDA_GRAPH=1 forces the eager
    // path.
    if (std::getenv("SPATIAL_DISABLE_CUDA_GRAPH") == nullptr) {
      bool all_ok = true;
      for (auto i = 0; i < num_buffers; ++i) {
        if (!capture_cuda_graph(
                streams[i], [this, i]() { enqueue_main(i); }, graph_main[i])) {
          all_ok = false;
          break;
        }
      }
      if (!all_ok) {
        for (auto &g : graph_main) {
          if (g) {
            cudaGraphExecDestroy(g);
            g = nullptr;
          }
        }
        WARN_LOG("CUDA graph capture failed — pipeline will run eagerly");
      } else {
        INFO_LOG("CUDA graphs captured for {} pipeline buffers", num_buffers);
        // Exercise the captured graphs (cudaGraphLaunch replay) once before
        // real traffic arrives, so a replay problem surfaces here rather
        // than on the first live buffer.
        execute_pipeline(&warmup_packet, true);
      }
      cudaDeviceSynchronize();
    }

    // Reset accumulator and counters after warmup runs.
    CUDA_CHECK(
        cudaMemset(d_visibilities_accumulator, 0, sizeof(TrimmedVisibilities)));
    visibilities_start_seq_num = 0;
    visibilities_has_start_seq = false;
    visibilities_missing_packets = 0;
  }
  ~LambdaCorrBeamOnlyGPUPipeline() {
    for (auto stream : streams) {
      cudaStreamDestroy(stream);
    }

    if (d_gains)
      cudaFree(d_gains);
    if (d_visibilities_accumulator)
      cudaFree(d_visibilities_accumulator);

    for (auto sample : d_samples_entry) {
      cudaFree(sample);
    }

    for (auto scale : d_scales) {
      cudaFree(scale);
    }

    for (auto weight : d_weights) {
      cudaFree(weight);
    }

    for (auto weight : d_weights_permuted) {
      cudaFree(weight);
    }

    for (auto correlator_input : d_correlator_input) {
      cudaFree(correlator_input);
    }

    for (auto correlator_output : d_correlator_output) {
      cudaFree(correlator_output);
    }

    for (auto beamformer_output : d_beamformer_output) {
      cudaFree(beamformer_output);
    }
    for (auto beamformer_data_output_half : d_beamformer_data_output_half) {
      cudaFree(beamformer_data_output_half);
    }

    for (auto samples_half : d_samples_half) {
      cudaFree(samples_half);
    }

    for (auto samples_consolidated_col_maj : d_samples_consolidated_col_maj) {
      cudaFree(samples_consolidated_col_maj);
    }

    for (auto p : d_samples_pre_align) {
      cudaFree(p);
    }
    for (auto p : d_samples_aligned) {
      cudaFree(p);
    }
    for (auto p : d_samples_reordered) {
      cudaFree(p);
    }
    for (auto p : d_channelizer_input) {
      cudaFree(p);
    }
    for (auto p : d_channelizer_output) {
      cudaFree(p);
    }
    if (d_subpacket_delays)
      cudaFree(d_subpacket_delays);
    if (d_stream_perm_recv)
      cudaFree(d_stream_perm_recv);
    if (d_stream_perm_pol)
      cudaFree(d_stream_perm_pol);

    for (auto event : start_run) {
      cudaEventDestroy(event);
    }
    for (auto event : stop_run) {
      cudaEventDestroy(event);
    }

    for (auto g : graph_main) {
      if (g)
        cudaGraphExecDestroy(g);
    }
    for (auto event : accumulate_done) {
      if (event)
        cudaEventDestroy(event);
    }
    if (visibilities_reset_done)
      cudaEventDestroy(visibilities_reset_done);
  };

  void dump_visibilities(const uint64_t end_seq_num = 0) override {
    int current_num_integrated_units_processed =
        num_correlation_units_integrated;
    if (current_num_integrated_units_processed == 0 || output_ == nullptr) {
      return;
    }
    INFO_LOG("Dumping correlations to host...");
    INFO_LOG("Current num integrated units processed is {}",
             current_num_integrated_units_processed);
    // GPU-side wait (not a host-blocking sync): make streams[0]'s upcoming
    // memcpy of d_visibilities_accumulator wait for every buffer's most
    // recent accumulate_visibilities to land first. accumulate_done is a
    // no-op wait until it has been recorded at least once.
    for (auto &event : accumulate_done) {
      cudaStreamWaitEvent(streams[0], event, 0);
    }
    const int visibilities_total_packets =
        current_num_integrated_units_processed *
        visibilities_total_packets_per_block;
    size_t block_num = output_->register_visibilities_block(
        visibilities_start_seq_num, end_seq_num, visibilities_missing_packets,
        visibilities_total_packets);
    visibilities_start_seq_num = 0;
    visibilities_has_start_seq = false;
    visibilities_missing_packets = 0;
    submit_visibilities_output(output_, block_num, d_visibilities_accumulator,
                               sizeof(TrimmedVisibilities), streams[0]);
    cudaMemsetAsync(d_visibilities_accumulator, 0, sizeof(TrimmedVisibilities),
                    streams[0]);
    num_correlation_units_integrated.store(0);
    // Record the reset so every buffer's next accumulate_visibilities (via
    // the wait above, in execute_pipeline) is ordered after it.
    cudaEventRecord(visibilities_reset_done, streams[0]);
  };
};
