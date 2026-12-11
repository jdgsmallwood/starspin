#pragma once

template <typename T> class LambdaGPUPipeline : public GPUPipeline {

private:
  int num_buffers;

  static constexpr int NR_TIMES_PER_BLOCK = 128 / 16; // fp16 pipeline

  static_assert((T::NR_PACKETS_FOR_CORRELATION * T::NR_TIME_STEPS_PER_PACKET) %
                        T::NR_FINE_CHANNELS ==
                    0,
                "NR_PACKETS_FOR_CORRELATION * NR_TIME_STEPS_PER_PACKET must "
                "divide evenly by NR_FINE_CHANNELS");
  // Per-fine-channel correlation blocks (keyed off untrimmed NR_FINE_CHANNELS).
  static constexpr int NR_BLOCKS_FOR_CORRELATION =
      (T::NR_PACKETS_FOR_CORRELATION * T::NR_TIME_STEPS_PER_PACKET /
       T::NR_FINE_CHANNELS) /
      NR_TIMES_PER_BLOCK;
  static constexpr int NR_BASELINES =
      T::NR_PADDED_RECEIVERS * (T::NR_PADDED_RECEIVERS + 1) / 2;
  static constexpr int NR_UNPADDED_BASELINES =
      T::NR_RECEIVERS * (T::NR_RECEIVERS + 1) / 2;
  // Pre-channelization time samples (used by coarse fine-delay correction).
  static constexpr int NR_TIME_STEPS_FOR_CORRELATION =
      T::NR_PACKETS_FOR_CORRELATION * T::NR_TIME_STEPS_PER_PACKET;
  // Post-channelization time samples per channel (shared with Output<T>).
  static constexpr int NR_TIME_STEPS_PER_FINE_CHANNEL =
      T::NR_TIME_STEPS_PER_FINE_CHANNEL;
  static_assert(NR_TIME_STEPS_PER_FINE_CHANNEL ==
                    NR_BLOCKS_FOR_CORRELATION * NR_TIMES_PER_BLOCK,
                "NR_TIME_STEPS_PER_FINE_CHANNEL (LambdaConfig) and "
                "NR_BLOCKS_FOR_CORRELATION * NR_TIMES_PER_BLOCK must agree");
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

  using TrimmedVisibilities =
      std::complex<float>[T::NR_CHANNELS][NR_UNPADDED_BASELINES]
                         [T::NR_POLARIZATIONS][T::NR_POLARIZATIONS];

  using DecompositionVisibilities =
      std::complex<float>[T::NR_CHANNELS][T::NR_POLARIZATIONS]
                         [T::NR_POLARIZATIONS][T::NR_RECEIVERS]
                         [T::NR_RECEIVERS];
  using Eigenvalues = float[T::NR_CHANNELS][T::NR_POLARIZATIONS]
                           [T::NR_POLARIZATIONS][T::NR_RECEIVERS];

  using BeamformerOutput =
      float[T::NR_CHANNELS][T::NR_POLARIZATIONS][T::NR_BEAMS]
           [NR_TIME_STEPS_PER_FINE_CHANNEL][COMPLEX];

  using HalfBeamformerOutput =
      __half[T::NR_CHANNELS][T::NR_POLARIZATIONS][T::NR_BEAMS]
            [NR_TIME_STEPS_PER_FINE_CHANNEL][COMPLEX];

  using BeamWeights = BeamWeightsT<T>;

  // Column-major planar samples matching corr_input_to_col_maj_cons and
  // ccglib's GEMM layout.
  using SamplesConsolidatedColMajType =
      __half[T::NR_CHANNELS][T::NR_POLARIZATIONS][COMPLEX]
            [NR_TIME_STEPS_PER_FINE_CHANNEL][T::NR_FPGA_SOURCES]
            [T::NR_RECEIVERS_PER_PACKET];

  // Mode axes:
  // a = unpadded baselines, c = post-channelization channels,
  // C = pre-channelization FPGA channels, f = fpga,
  // g = packets for correlation + 2, m = beam, n = receivers per packet,
  // p = polarization, q = second polarization, r = receiver,
  // s = time samples per channel, u = time steps per packet, z = complex.
  inline static const std::vector<int> modePacket{'C', 'g', 'f', 'u',
                                                  'n', 'p', 'z'};
  inline static const std::vector<int> modePacketPreAlign{'f', 'g', 'u', 'C',
                                                          'n', 'p', 'z'};
  inline static const std::vector<int> modeCUFFTInput{'c', 'p', 'm', 's', 'z'};
  inline static const std::vector<int> modeVisCorrTrimmed{'c', 'a', 'p', 'q',
                                                          'z'};
  inline static const std::vector<int> modeVisDecomp{'c', 'p', 'q', 'a', 'z'};
  inline static const std::vector<int> modeBeamCCGLIB{'c', 'p', 'z', 'm', 's'};
  inline static const std::vector<int> modeWeightsInput{'c', 'p', 'm', 'r',
                                                        'z'};
  inline static const std::vector<int> modeWeightsCCGLIB{'c', 'p', 'z', 'm',
                                                         'r'};

  inline static const std::unordered_map<int, int64_t> extent = {
      {'a', NR_UNPADDED_BASELINES},
      {'c', T::NR_CHANNELS},
      {'C', T::NR_FPGA_CHANNELS},
      {'f', T::NR_FPGA_SOURCES},
      {'g', T::NR_PACKETS_FOR_CORRELATION + 2},
      {'m', T::NR_BEAMS},
      {'n', T::NR_RECEIVERS_PER_PACKET},
      {'p', T::NR_POLARIZATIONS},
      {'q', T::NR_POLARIZATIONS},
      {'r', T::NR_RECEIVERS},
      {'s', NR_BLOCKS_FOR_CORRELATION *NR_TIMES_PER_BLOCK},
      {'u', T::NR_TIME_STEPS_PER_PACKET},
      {'z', 2},
  };

  CutensorSetup tensor_16;
  CutensorSetup tensor_32;

  int current_buffer;
  std::atomic<int> last_frame_processed;
  std::atomic<int> num_integrated_units_processed;
  std::atomic<int> num_correlation_units_integrated;

  tcc::Correlator correlator;

  struct PipelineResources {
    cudaStream_t stream;
    cudaStream_t host_stream;
    ManagedCufftPlan fft_plan;
    ManagedCufftPlan fine_delay_fft_plan;

    DevicePtr<typename T::FineDelayWorkspace> fine_delay_workspace;
    DevicePtr<typename T::InputPacketSamplesType> samples_entry;
    DevicePtr<typename T::PacketScalesType> scales;
    DevicePtr<typename T::HalfPacketSamplesType> samples_half,
        samples_pre_align;
    DevicePtr<typename T::HalfPacketAlignedSamplesType> samples_aligned,
        samples_reordered;
    DevicePtr<SamplesConsolidatedColMajType> samples_consolidated_col_maj;
    DevicePtr<typename T::FFTCUFFTInputType> samples_cufft_input;
    DevicePtr<typename T::FFTCUFFTOutputType> samples_cufft_output;
    DevicePtr<typename T::FFTOutputType> cufft_downsampled_output;
    DevicePtr<BeamWeights> weights, weights_permuted, weights_updated;
    DevicePtr<BeamformerOutput> beamformer_output;
    DevicePtr<HalfBeamformerOutput> beamformer_data_output_half;
    DevicePtr<void> cufft_work_area;

    // Fine-channelization scratch (allocated only when T::NR_FINE_CHANNELS >
    // 1).
    DevicePtr<typename FineChannelizer<T>::FilterInputType> channelizer_input;
    DevicePtr<typename FineChannelizer<T>::FilterOutputType> channelizer_output;

    // Correlator I/O
    DevicePtr<CorrelatorInput> correlator_input;
    DevicePtr<CorrelatorOutput> correlator_output;

    // Intermediate visibility layout buffers
    DevicePtr<TrimmedVisibilities> visibilities_trimmed, visibilities_permuted;

    // Per-block correlation matrix (input to cuSOLVER, overwritten in-place
    // with eigenvectors on output).
    DevicePtr<DecompositionVisibilities> decomp_visibilities;

    // Per-block eigenvalues (ascending order from cuSOLVER).
    DevicePtr<Eigenvalues> eigenvalues;

    // cuSOLVER handles / workspace
    cusolverDnHandle_t cusolver_handle = nullptr;
    cusolverDnParams_t cusolver_params = nullptr;
    DevicePtr<int> cusolver_info; // [CUSOLVER_BATCH_SIZE]
    DevicePtr<void> cusolver_work_device;
    void *cusolver_work_host = nullptr;
    size_t cusolver_work_device_size = 0;
    size_t cusolver_work_host_size = 0;
    std::unique_ptr<ccglib::pipeline::Pipeline> gemm_handle;

    // Instantiated CUDA graphs of the static mid-pipeline sections:
    //   graph_align:    packetToPreAlign + apply_delays + reorder_streams
    //   graph_pre_corr: channelize/reshape + TCC + corr_to_trimmed + unpack
    //   graph_post:     visibility accumulation + beamforming + output layout
    // nullptr selects eager execution.
    cudaGraphExec_t graph_align = nullptr;
    cudaGraphExec_t graph_pre_corr = nullptr;
    cudaGraphExec_t graph_post = nullptr;

    // Recorded on `stream` after the post-eigendecomposition section so
    // dump_visibilities can order reads on the GPU without device-wide sync.
    cudaEvent_t accumulate_done = nullptr;

    PipelineResources(CUdevice cu_device, size_t work_size)
        : fine_delay_workspace(
              make_device_ptr_if<typename T::FineDelayWorkspace,
                                 T::NR_FINE_CHANNELS == 1>()),
          samples_entry(make_device_ptr<typename T::InputPacketSamplesType>()),
          scales(make_device_ptr<typename T::PacketScalesType>()),
          samples_half(make_device_ptr<typename T::HalfPacketSamplesType>()),
          samples_pre_align(
              make_device_ptr<typename T::HalfPacketSamplesType>()),
          samples_aligned(
              make_device_ptr<typename T::HalfPacketAlignedSamplesType>()),
          samples_reordered(
              make_device_ptr<typename T::HalfPacketAlignedSamplesType>()),
          samples_consolidated_col_maj(
              make_device_ptr<SamplesConsolidatedColMajType>()),
          channelizer_input(
              make_device_ptr_if<typename FineChannelizer<T>::FilterInputType,
                                 (T::NR_FINE_CHANNELS > 1)>()),
          channelizer_output(
              make_device_ptr_if<typename FineChannelizer<T>::FilterOutputType,
                                 (T::NR_FINE_CHANNELS > 1)>()),
          samples_cufft_input(make_device_ptr_if<typename T::FFTCUFFTInputType,
                                                 T::NR_FINE_CHANNELS == 1>()),
          samples_cufft_output(
              make_device_ptr_if<typename T::FFTCUFFTOutputType,
                                 T::NR_FINE_CHANNELS == 1>()),
          cufft_downsampled_output(
              make_device_ptr_if<typename T::FFTOutputType,
                                 T::NR_FINE_CHANNELS == 1>()),
          beamformer_data_output_half(make_device_ptr<HalfBeamformerOutput>()),
          weights(make_device_ptr<BeamWeights>()),
          weights_permuted(make_device_ptr<BeamWeights>()),
          weights_updated(make_device_ptr<BeamWeights>()),
          beamformer_output(make_device_ptr<BeamformerOutput>()),
          correlator_input(make_device_ptr<CorrelatorInput>()),
          correlator_output(make_device_ptr<CorrelatorOutput>()),
          visibilities_trimmed(make_device_ptr<TrimmedVisibilities>()),
          visibilities_permuted(make_device_ptr<TrimmedVisibilities>()),
          decomp_visibilities(make_device_ptr<DecompositionVisibilities>()),
          eigenvalues(make_device_ptr<Eigenvalues>()),
          cusolver_info(
              make_device_ptr<int>(CUSOLVER_BATCH_SIZE * sizeof(int))),
          cufft_work_area(
              make_device_ptr_if<void, T::NR_FINE_CHANNELS == 1>(work_size)) {
      // Stream Creation
      CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      CUDA_CHECK(
          cudaStreamCreateWithFlags(&host_stream, cudaStreamNonBlocking));

      CUSOLVER_CHECK(cusolverDnCreate(&cusolver_handle));
      CUSOLVER_CHECK(cusolverDnCreateParams(&cusolver_params));
      CUSOLVER_CHECK(cusolverDnSetStream(cusolver_handle, stream));

      CUSOLVER_CHECK(cusolverDnXsyevBatched_bufferSize(
          cusolver_handle, cusolver_params, CUSOLVER_EIG_MODE_VECTOR,
          CUBLAS_FILL_MODE_UPPER, T::NR_RECEIVERS, CUDA_C_32F,
          reinterpret_cast<void *>(decomp_visibilities.get()), T::NR_RECEIVERS,
          CUDA_R_32F, reinterpret_cast<void *>(eigenvalues.get()), CUDA_C_32F,
          &cusolver_work_device_size, &cusolver_work_host_size,
          CUSOLVER_BATCH_SIZE));

      cusolver_work_device = make_device_ptr<void>(cusolver_work_device_size);
      cusolver_work_host = std::malloc(cusolver_work_host_size);

      const std::complex<float> alpha_ccglib = {1, 0};
      const std::complex<float> beta_ccglib = {0, 0};
      // GEMM Initialization
      gemm_handle = std::make_unique<ccglib::pipeline::Pipeline>(
          T::NR_CHANNELS * T::NR_POLARIZATIONS, T::NR_BEAMS,
          NR_TIMES_PER_BLOCK * NR_BLOCKS_FOR_CORRELATION, T::NR_RECEIVERS,
          cu_device, stream, ccglib::complex_planar, ccglib::complex_planar,
          ccglib::mma::row_major, ccglib::mma::col_major,
          ccglib::mma::row_major, ccglib::ValueType::float16,
          ccglib::ValueType::float32, ccglib::mma::opt, alpha_ccglib,
          beta_ccglib);
    }

    ~PipelineResources() {
      if (graph_align)
        cudaGraphExecDestroy(graph_align);
      if (graph_pre_corr)
        cudaGraphExecDestroy(graph_pre_corr);
      if (graph_post)
        cudaGraphExecDestroy(graph_post);
      if (accumulate_done)
        cudaEventDestroy(accumulate_done);
      cudaStreamDestroy(stream);
      cudaStreamDestroy(host_stream);
      if (cusolver_handle)
        cusolverDnDestroy(cusolver_handle);
      if (cusolver_params)
        cusolverDnDestroyParams(cusolver_params);
      if (cusolver_work_host)
        std::free(cusolver_work_host);
    }

    PipelineResources(PipelineResources &&) = delete;
    PipelineResources &operator=(PipelineResources &&) = delete;

    PipelineResources(const PipelineResources &) = delete;
    PipelineResources &operator=(const PipelineResources &) = delete;
  };

  BeamWeights *h_weights;
  // Periodically refreshes b.weights for tracked beam targets (no-op when
  // steering is disabled).
  BeamSteering<T> beam_steering_;
  TrimmedVisibilities *d_visibilities_accumulator = nullptr;

  // Recorded on buffers[0].stream after dump_visibilities resets
  // d_visibilities_accumulator so subsequent accumulations wait on the GPU.
  cudaEvent_t visibilities_reset_done = nullptr;

  typename T::AntennaGains *d_gains = nullptr;
  // Fine-channel phase delay table [chan][recv][bin] (NR_FINE_CHANNELS == 1
  // only).
  float2 *d_fine_delay_phases = nullptr;
  bool has_fine_delays = false;
  // Shared gpu-filter channelizer (constructed only when NR_FINE_CHANNELS > 1).
  std::unique_ptr<FineChannelizer<T>> channelizer_;
  // Resource addresses must stay fixed while streams and graphs use them.
  std::deque<PipelineResources> buffers;
  int *d_subpacket_delays = nullptr;
  // [NR_RECEIVERS * NR_POL] canonical -> source flat receiver (identity
  // default).
  int *d_stream_perm_recv = nullptr;
  // [NR_RECEIVERS * NR_POL] canonical -> source hardware polarization slot
  // (identity default).
  int *d_stream_perm_pol = nullptr;
  uint64_t visibilities_start_seq_num = 0;
  bool visibilities_has_start_seq = false;
  static constexpr int visibilities_total_packets_per_block =
      T::NR_FPGA_CHANNELS * T::NR_PACKETS_FOR_CORRELATION * T::NR_FPGA_SOURCES;
  int visibilities_missing_packets = 0;
  cusolverEigMode_t cusolver_jobz;
  cublasFillMode_t cusolver_uplo;
  static constexpr int CUSOLVER_BATCH_SIZE =
      T::NR_CHANNELS * T::NR_POLARIZATIONS * T::NR_POLARIZATIONS;

public:
  static constexpr size_t NR_BENCHMARKING_RUNS = 100;
  size_t benchmark_runs_done = 0;
  cudaEvent_t start_run[NR_BENCHMARKING_RUNS]{},
      stop_run[NR_BENCHMARKING_RUNS]{};
  // Stage-boundary benchmark events: pre_corr_done follows correlation,
  // eigen_done follows cuSOLVER, and stop_run closes beamforming and output.
  cudaEvent_t pre_corr_done[NR_BENCHMARKING_RUNS]{},
      eigen_done[NR_BENCHMARKING_RUNS]{};

  void execute_pipeline(FinalPacketData *packet_data,
                        const bool dummy_run = false) override {

    auto &b = buffers[current_buffer];
    // Refresh steered weights on every buffer stream when due (no-op when
    // beam steering is disabled). Runs on the single feeder thread before any
    // work below reads b.weights.
    beam_steering_.maybe_refresh_for_block(packet_data->start_seq_id,
                                           dummy_run);

    const uint64_t start_seq_num = packet_data->start_seq_id;
    const uint64_t end_seq_num = packet_data->end_seq_id;
    if (!dummy_run) {
      if (!visibilities_has_start_seq) {
        visibilities_start_seq_num = start_seq_num;
        visibilities_has_start_seq = true;
      }
      visibilities_missing_packets += packet_data->get_num_missing_packets();
    }

    // Record GPU start event
    cudaEventRecord(start_run[benchmark_runs_done], b.stream);

    const size_t block_num =
        output_ != nullptr && !dummy_run
            ? output_->register_beam_data_block_with_arrivals(*packet_data)
            : std::numeric_limits<size_t>::max();

    LambdaPipelineIngest<T>::ingest_and_scale(
        this->state_, packet_data, b.stream, b.host_stream,
        b.samples_entry.get(), b.scales.get(), d_gains, b.samples_half.get(),
        dummy_run);

    // Alignment section: permute + apply_delays + reorder -> samples_reordered.
    if (b.graph_align != nullptr) {
      CUDA_CHECK(cudaGraphLaunch(b.graph_align, b.stream));
    } else {
      enqueue_alignment(b);
    }

    // Fine-channel phase delay correction (only when NR_FINE_CHANNELS == 1).
    if constexpr (T::NR_FINE_CHANNELS == 1) {
      if (has_fine_delays) {
        apply_fine_delay_correction(b);
      }
    }

    // Correlation section: reshape/channelize + TCC + trimming + unpack.
    if (b.graph_pre_corr != nullptr) {
      CUDA_CHECK(cudaGraphLaunch(b.graph_pre_corr, b.stream));
    } else {
      enqueue_pre_corr(b);
    }

    cudaEventRecord(pre_corr_done[benchmark_runs_done], b.stream);

    // Run cuSOLVER eagerly outside the CUDA graphs because it may perform
    // host-side work per call.
    CUSOLVER_CHECK(cusolverDnXsyevBatched(
        b.cusolver_handle, b.cusolver_params, cusolver_jobz, cusolver_uplo,
        T::NR_RECEIVERS, CUDA_C_32F,
        reinterpret_cast<void *>(b.decomp_visibilities.get()), T::NR_RECEIVERS,
        CUDA_R_32F, reinterpret_cast<void *>(b.eigenvalues.get()), CUDA_C_32F,
        b.cusolver_work_device.get(), b.cusolver_work_device_size,
        b.cusolver_work_host, b.cusolver_work_host_size, b.cusolver_info.get(),
        CUSOLVER_BATCH_SIZE));

    cudaEventRecord(eigen_done[benchmark_runs_done], b.stream);

    // Order accumulation after the most recent visibility reset on the GPU.
    cudaStreamWaitEvent(b.stream, visibilities_reset_done, 0);

    // Post-eigendecomposition section: accumulation, beamforming, and output.
    if (b.graph_post != nullptr) {
      CUDA_CHECK(cudaGraphLaunch(b.graph_post, b.stream));
    } else {
      enqueue_post_eigen(b);
    }

    cudaEventRecord(b.accumulate_done, b.stream);

    // Compute post-beamform FFT spectra only when pre-correlation fine
    // channelization is disabled.
    if constexpr (T::NR_FINE_CHANNELS == 1) {
      CUFFT_CHECK(cufftXtExec(b.fft_plan, (void *)b.samples_cufft_input.get(),
                              (void *)b.samples_cufft_output.get(),
                              CUFFT_FORWARD));

      detect_and_downsample_fft_launch(
          (float2 *)b.samples_cufft_output.get(),
          (float *)b.cufft_downsampled_output.get(), T::NR_CHANNELS,
          T::NR_POLARIZATIONS,
          T::NR_TIME_STEPS_PER_PACKET * T::NR_PACKETS_FOR_CORRELATION,
          T::NR_BEAMS, T::FFT_DOWNSAMPLE_FACTOR, b.stream);
    }
    cudaEventRecord(stop_run[benchmark_runs_done], b.stream);

    // Output handling
    if (output_ != nullptr && !dummy_run) {
      size_t eigenvalue_block_num =
          output_->register_eigendecomposition_data_block(start_seq_num,
                                                          end_seq_num);
      size_t fft_block_num =
          T::NR_FINE_CHANNELS == 1
              ? output_->register_fft_block(start_seq_num, end_seq_num)
              : std::numeric_limits<size_t>::max();

      submit_beam_output(output_, block_num,
                         b.beamformer_data_output_half.get(),
                         sizeof(HalfBeamformerOutput), b.stream);

      submit_eigen_output(output_, eigenvalue_block_num,
                          b.decomp_visibilities.get(),
                          sizeof(DecompositionVisibilities),
                          b.eigenvalues.get(), sizeof(Eigenvalues), b.stream);

      submit_fft_output(output_, fft_block_num,
                        b.cufft_downsampled_output.get(),
                        sizeof(typename T::FFTOutputType), b.stream);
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

  // ---- Static mid-pipeline sections -----------------------------------
  // Each method operates only on device pointers fixed for the lifetime of a
  // PipelineResources instance, allowing capture into CUDA graphs.

  // Part 1: permute, apply integer delays, and reorder receivers into
  // canonical antenna-ID order.
  void enqueue_alignment(PipelineResources &b) {
    tensor_16.runPermutation("packetToPreAlign", alpha,
                             (__half *)b.samples_half.get(),
                             (__half *)b.samples_pre_align.get(), b.stream);

    apply_delays_launch(
        (__half *)b.samples_pre_align.get(), (__half *)b.samples_aligned.get(),
        d_subpacket_delays, T::NR_RECEIVERS_PER_PACKET, T::NR_FPGA_SOURCES,
        T::NR_PACKETS_FOR_CORRELATION, T::NR_POLARIZATIONS, T::NR_FPGA_CHANNELS,
        T::NR_TIME_STEPS_PER_PACKET, b.stream);

    reorder_streams_launch<T::NR_FPGA_SOURCES, T::NR_PACKETS_FOR_CORRELATION,
                           T::NR_TIME_STEPS_PER_PACKET, T::NR_FPGA_CHANNELS,
                           T::NR_RECEIVERS_PER_PACKET, T::NR_POLARIZATIONS>(
        (__half *)b.samples_aligned.get(), (__half *)b.samples_reordered.get(),
        d_stream_perm_recv, d_stream_perm_pol, b.stream);
  }

  // Part 2: channelize or reshape into correlator input, correlate with TCC,
  // trim padded baselines, and unpack Hermitian matrices for cuSOLVER.
  void enqueue_pre_corr(PipelineResources &b) {
    if constexpr (T::NR_FINE_CHANNELS > 1) {
      reorder_to_filter_input<T::NR_FPGA_CHANNELS, T::NR_POLARIZATIONS,
                              T::NR_RECEIVERS, T::NR_RECEIVERS_PER_PACKET,
                              T::NR_TIME_STEPS_PER_PACKET,
                              T::NR_PACKETS_FOR_CORRELATION,
                              FineChannelizer<T>::NR_TAPS, T::NR_FINE_CHANNELS>(
          (__half *)b.samples_reordered.get(),
          (float2 *)b.channelizer_input.get(), b.stream);

      channelizer_->launchAsync(b.stream, b.channelizer_input.get(),
                                b.channelizer_output.get());

      channelizer_output_to_corr_input<
          T::NR_FPGA_CHANNELS, T::NR_FINE_CHANNELS,
          T::NR_FINE_CHANNEL_EDGE_TRIM, T::NR_POLARIZATIONS, T::NR_RECEIVERS,
          T::NR_PADDED_RECEIVERS, NR_BLOCKS_FOR_CORRELATION,
          NR_TIMES_PER_BLOCK>((const __half2 *)b.channelizer_output.get(),
                              (__half *)b.correlator_input.get(), b.stream,
                              channelizer_->deripple_gains());
    } else {
      aligned_to_corr_input<T::NR_CHANNELS, T::NR_POLARIZATIONS,
                            T::NR_RECEIVERS, T::NR_RECEIVERS_PER_PACKET,
                            T::NR_TIME_STEPS_PER_PACKET,
                            T::NR_PACKETS_FOR_CORRELATION,
                            T::NR_PADDED_RECEIVERS, NR_TIMES_PER_BLOCK>(
          (__half *)b.samples_reordered.get(),
          (__half *)b.correlator_input.get(), b.stream);
    }

    correlator.launchAsync((CUstream)b.stream,
                           (CUdeviceptr)b.correlator_output.get(),
                           (CUdeviceptr)b.correlator_input.get());

    // Trim padded baselines directly into visibilities_trimmed; accumulation
    // runs in enqueue_post_eigen after cuSOLVER staggers buffer access.
    corr_to_trimmed((float *)b.correlator_output.get(),
                    (float *)b.visibilities_trimmed.get(), T::NR_CHANNELS,
                    NR_BASELINES, NR_UNPADDED_BASELINES,
                    T::NR_POLARIZATIONS * T::NR_POLARIZATIONS * 2, b.stream);

    tensor_32.runPermutation("visCorrToDecomp", alpha_32,
                             (float *)b.visibilities_trimmed.get(),
                             (float *)b.visibilities_permuted.get(), b.stream);
    unpack_triangular_baseline_batch_launch<cuComplex>(
        (cuComplex *)b.visibilities_permuted.get(),
        (cuComplex *)b.decomp_visibilities.get(), T::NR_RECEIVERS,
        T::NR_CHANNELS * T::NR_POLARIZATIONS * T::NR_POLARIZATIONS,
        T::NR_CHANNELS, b.stream);
  }

  // Apply fine-channel phase delay correction to samples_reordered (eager).
  void apply_fine_delay_correction(PipelineResources &b) {
    float2 *ws = (float2 *)b.fine_delay_workspace.get();
    __half2 *aligned = (__half2 *)b.samples_reordered.get();

    fine_delay_scatter_launch<
        T::NR_FPGA_CHANNELS, T::NR_PACKETS_FOR_CORRELATION,
        T::NR_TIME_STEPS_PER_PACKET, T::NR_RECEIVERS, T::NR_POLARIZATIONS>(
        aligned, ws, b.stream);

    CUFFT_CHECK(cufftXtExec(b.fine_delay_fft_plan, ws, ws, CUFFT_FORWARD));

    fine_delay_phase_multiply_launch<T::NR_FPGA_CHANNELS, T::NR_RECEIVERS,
                                     T::NR_POLARIZATIONS,
                                     NR_TIME_STEPS_FOR_CORRELATION>(
        ws, d_fine_delay_phases, b.stream);

    CUFFT_CHECK(cufftXtExec(b.fine_delay_fft_plan, ws, ws, CUFFT_INVERSE));

    constexpr float inv_n = 1.0f / NR_TIME_STEPS_FOR_CORRELATION;
    fine_delay_gather_launch<T::NR_FPGA_CHANNELS, T::NR_PACKETS_FOR_CORRELATION,
                             T::NR_TIME_STEPS_PER_PACKET, T::NR_RECEIVERS,
                             T::NR_POLARIZATIONS>(ws, aligned, inv_n, b.stream);
  }

  // Part 3: accumulate visibilities, update beam weights, beamform, and
  // format beam outputs.
  void enqueue_post_eigen(PipelineResources &b) {
    accumulate_visibilities((float *)b.visibilities_trimmed.get(),
                            (float *)d_visibilities_accumulator,
                            2 * NR_UNPADDED_BASELINES * T::NR_POLARIZATIONS *
                                T::NR_POLARIZATIONS * T::NR_CHANNELS,
                            b.stream);

    // Beamform the same (optionally fine-channelized) samples passed to TCC.
    corr_input_to_col_maj_cons<T::NR_CHANNELS, T::NR_POLARIZATIONS,
                               T::NR_RECEIVERS, T::NR_RECEIVERS_PER_PACKET,
                               T::NR_PADDED_RECEIVERS,
                               NR_BLOCKS_FOR_CORRELATION, NR_TIMES_PER_BLOCK>(
        (__half *)b.correlator_input.get(),
        (__half *)b.samples_consolidated_col_maj.get(), b.stream);

    update_weights((__half *)b.weights.get(), (__half *)b.weights_updated.get(),
                   T::NR_BEAMS, T::NR_RECEIVERS, T::NR_CHANNELS,
                   T::NR_POLARIZATIONS, (float *)b.eigenvalues.get(),
                   (float *)b.visibilities_trimmed.get(), b.stream);

    tensor_16.runPermutation("weightsInputToCCGLIB", alpha,
                             (__half *)b.weights_updated.get(),
                             (__half *)b.weights_permuted.get(), b.stream);

    b.gemm_handle->Run((CUdeviceptr)b.weights_permuted.get(),
                       (CUdeviceptr)b.samples_consolidated_col_maj.get(),
                       (CUdeviceptr)b.beamformer_output.get());

    beam_ccglib_to_half_output<T::NR_CHANNELS, T::NR_POLARIZATIONS, T::NR_BEAMS,
                               NR_TIME_STEPS_PER_FINE_CHANNEL>(
        (float *)b.beamformer_output.get(),
        (__half *)b.beamformer_data_output_half.get(), b.stream);

    if constexpr (T::NR_FINE_CHANNELS == 1) {
      tensor_32.runPermutation("beamToCUFFTInput", alpha_32,
                               (float *)b.beamformer_output.get(),
                               (float *)b.samples_cufft_input.get(), b.stream);
    }
  }

  LambdaGPUPipeline(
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
        tensor_16(extent, CUTENSOR_R_16F, 128),
        tensor_32(extent, CUTENSOR_R_32F, 128),
        cusolver_jobz(CUSOLVER_EIG_MODE_VECTOR),
        cusolver_uplo(CUBLAS_FILL_MODE_UPPER)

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

    const long long CUFFT_FFT_SIZE = NR_TIME_STEPS_PER_FINE_CHANNEL;
    long long N[] = {CUFFT_FFT_SIZE};
    const size_t NUM_TOTAL_BATCHES =
        T::NR_BEAMS * T::NR_CHANNELS * T::NR_POLARIZATIONS;

    CUDA_CHECK(cudaMalloc((void **)&d_visibilities_accumulator,
                          sizeof(TrimmedVisibilities)));
    CUDA_CHECK(
        cudaMemset(d_visibilities_accumulator, 0, sizeof(TrimmedVisibilities)));
    CUDA_CHECK(cudaEventCreateWithFlags(&visibilities_reset_done,
                                        cudaEventDisableTiming));

    CUDA_CHECK(cudaMalloc((void **)&d_subpacket_delays,
                          sizeof(int) * T::NR_FPGA_SOURCES));
    CUDA_CHECK(
        cudaMemset(d_subpacket_delays, 0, sizeof(int) * T::NR_FPGA_SOURCES));

    CUDA_CHECK(cudaMalloc((void **)&d_gains, sizeof(typename T::AntennaGains)));
    auto default_gains = get_default_gains<T::NR_FPGA_CHANNELS, T::NR_RECEIVERS,
                                           T::NR_POLARIZATIONS>();
    CUDA_CHECK(cudaMemcpy(d_gains, default_gains.data(),
                          sizeof(typename T::AntennaGains), cudaMemcpyDefault));

    // Fine-delay phase table (used only when NR_FINE_CHANNELS == 1).
    if constexpr (T::NR_FINE_CHANNELS == 1) {
      CUDA_CHECK(cudaMalloc((void **)&d_fine_delay_phases,
                            sizeof(typename T::FineDelayPhases)));
      std::vector<float2> identity(T::NR_FPGA_CHANNELS * T::NR_RECEIVERS *
                                       NR_TIME_STEPS_FOR_CORRELATION,
                                   {1.0f, 0.0f});
      CUDA_CHECK(cudaMemcpy(d_fine_delay_phases, identity.data(),
                            sizeof(typename T::FineDelayPhases),
                            cudaMemcpyDefault));
    }

    // Stream reorder permutation tables: identity by default.
    // Indexed by canonical_recv_flat * NR_POLARIZATIONS + canonical_pol.
    {
      constexpr int NR_RECVS = T::NR_FPGA_SOURCES * T::NR_RECEIVERS_PER_PACKET;
      constexpr int NR_PERM = NR_RECVS * (int)T::NR_POLARIZATIONS;
      CUDA_CHECK(
          cudaMalloc((void **)&d_stream_perm_recv, sizeof(int) * NR_PERM));
      CUDA_CHECK(
          cudaMalloc((void **)&d_stream_perm_pol, sizeof(int) * NR_PERM));
      std::vector<int> identity_recv(NR_PERM), identity_pol(NR_PERM);
      for (int i = 0; i < NR_RECVS; ++i)
        for (int p = 0; p < (int)T::NR_POLARIZATIONS; ++p) {
          identity_recv[i * T::NR_POLARIZATIONS + p] = i;
          identity_pol[i * T::NR_POLARIZATIONS + p] = p;
        }
      CUDA_CHECK(cudaMemcpy(d_stream_perm_recv, identity_recv.data(),
                            sizeof(int) * NR_PERM, cudaMemcpyDefault));
      CUDA_CHECK(cudaMemcpy(d_stream_perm_pol, identity_pol.data(),
                            sizeof(int) * NR_PERM, cudaMemcpyDefault));
    }

    last_frame_processed = 0;
    num_integrated_units_processed = 0;
    num_correlation_units_integrated = 0;
    current_buffer = 0;
    CUdevice cu_device;
    cuDeviceGet(&cu_device, 0);

    if constexpr (T::NR_FINE_CHANNELS > 1) {
      channelizer_ = std::make_unique<FineChannelizer<T>>(cu_device);
    }

    size_t work_size = 0;
    if constexpr (T::NR_FINE_CHANNELS == 1) {
      // Temporary plan to calculate work_size.
      cufftHandle temp_plan;
      CUFFT_CHECK(cufftCreate(&temp_plan));
      CUFFT_CHECK(cufftXtMakePlanMany(temp_plan, 1, N, NULL, 1, CUFFT_FFT_SIZE,
                                      CUDA_C_32F, NULL, 1, CUFFT_FFT_SIZE,
                                      CUDA_C_32F, NUM_TOTAL_BATCHES, &work_size,
                                      CUDA_C_32F));
      cufftDestroy(temp_plan);
    }

    tensor_16.addTensor(modePacket, "packet");
    tensor_16.addTensor(modePacketPreAlign, "prealign");
    tensor_16.addTensor(modeWeightsInput, "weightsInput");
    tensor_16.addTensor(modeWeightsCCGLIB, "weightsCCGLIB");
    tensor_32.addTensor(modeCUFFTInput, "cufftInput");
    tensor_32.addTensor(modeVisDecomp, "visDecomp");
    tensor_32.addTensor(modeVisCorrTrimmed, "visCorrTrimmed");
    tensor_32.addTensor(modeBeamCCGLIB, "beamCCGLIB");

    tensor_16.addPermutation("packet", "prealign", CUTENSOR_COMPUTE_DESC_16F,
                             "packetToPreAlign");
    tensor_16.addPermutation("weightsInput", "weightsCCGLIB",
                             CUTENSOR_COMPUTE_DESC_16F, "weightsInputToCCGLIB");
    tensor_32.addPermutation("visCorrTrimmed", "visDecomp",
                             CUTENSOR_COMPUTE_DESC_32F, "visCorrToDecomp");
    tensor_32.addPermutation("beamCCGLIB", "cufftInput",
                             CUTENSOR_COMPUTE_DESC_32F, "beamToCUFFTInput");

    for (int i = 0; i < num_buffers; ++i) {
      buffers.emplace_back(cu_device, work_size);

      auto &b = buffers.back();
      CUDA_CHECK(
          cudaEventCreateWithFlags(&b.accumulate_done, cudaEventDisableTiming));
      CUDA_CHECK(cudaMemsetAsync(b.correlator_input.get(), 0,
                                 sizeof(CorrelatorInput), b.stream));
      if constexpr (T::NR_FINE_CHANNELS == 1) {
        CUFFT_CHECK(
            cufftXtMakePlanMany(b.fft_plan, 1, N, NULL, 1, CUFFT_FFT_SIZE,
                                CUDA_C_32F, NULL, 1, CUFFT_FFT_SIZE, CUDA_C_32F,
                                NUM_TOTAL_BATCHES, &work_size, CUDA_C_32F));
        CUFFT_CHECK(cufftSetStream(b.fft_plan, b.stream));
        CUFFT_CHECK(cufftSetWorkArea(b.fft_plan, b.cufft_work_area.get()));

        // Batched 1-D FFT over the correlation block for fine-delay phase
        // correction.
        constexpr long long FINE_N = NR_TIME_STEPS_FOR_CORRELATION;
        long long fine_n[] = {FINE_N};
        const long long FINE_BATCHES =
            T::NR_FPGA_CHANNELS * T::NR_RECEIVERS * T::NR_POLARIZATIONS;
        size_t fine_ws = 0;
        CUFFT_CHECK(cufftXtMakePlanMany(b.fine_delay_fft_plan, 1, fine_n,
                                        nullptr, 1, FINE_N, CUDA_C_32F, nullptr,
                                        1, FINE_N, CUDA_C_32F, FINE_BATCHES,
                                        &fine_ws, CUDA_C_32F));
        CUFFT_CHECK(cufftSetStream(b.fine_delay_fft_plan, b.stream));
      }

      CUDA_CHECK(cudaMemcpyAsync(b.weights.get(), h_weights,
                                 sizeof(BeamWeights), cudaMemcpyDefault,
                                 b.stream));
      tensor_16.runPermutation("weightsInputToCCGLIB", alpha,
                               (__half *)b.weights.get(),
                               (__half *)b.weights_permuted.get(), b.stream);
      // Register before warmup so the first refresh steers every buffer.
      beam_steering_.register_buffer(b.weights.get(), b.stream);
    }
    for (size_t i = 0; i < NR_BENCHMARKING_RUNS; ++i) {
      CUDA_CHECK(cudaEventCreate(&start_run[i]));
      CUDA_CHECK(cudaEventCreate(&stop_run[i]));
      CUDA_CHECK(cudaEventCreate(&pre_corr_done[i]));
      CUDA_CHECK(cudaEventCreate(&eigen_done[i]));
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    // Warm up libraries and JIT kernels before attempting CUDA graph capture.
    typename T::PacketFinalDataType warmup_packet;
    std::memset(warmup_packet.samples, 0,
                warmup_packet.get_samples_elements_size());
    std::memset(warmup_packet.scales, 0,
                warmup_packet.get_scales_element_size());
    std::memset(warmup_packet.arrivals, 0, warmup_packet.get_arrivals_size());
    execute_pipeline(&warmup_packet, true);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Capture the three static mid-pipeline sections per buffer into CUDA
    // graphs. Any failure falls back to eager execution; setting
    // SPATIAL_DISABLE_CUDA_GRAPH disables capture.
    if (std::getenv("SPATIAL_DISABLE_CUDA_GRAPH") == nullptr) {
      bool all_ok = true;
      for (auto &b : buffers) {
        if (!capture_cuda_graph(
                b.stream, [this, &b] { enqueue_alignment(b); },
                b.graph_align) ||
            !capture_cuda_graph(
                b.stream, [this, &b] { enqueue_pre_corr(b); },
                b.graph_pre_corr) ||
            !capture_cuda_graph(
                b.stream, [this, &b] { enqueue_post_eigen(b); },
                b.graph_post)) {
          all_ok = false;
          break;
        }
      }
      if (!all_ok) {
        for (auto &b : buffers) {
          if (b.graph_align) {
            cudaGraphExecDestroy(b.graph_align);
            b.graph_align = nullptr;
          }
          if (b.graph_pre_corr) {
            cudaGraphExecDestroy(b.graph_pre_corr);
            b.graph_pre_corr = nullptr;
          }
          if (b.graph_post) {
            cudaGraphExecDestroy(b.graph_post);
            b.graph_post = nullptr;
          }
        }
        WARN_LOG("CUDA graph capture failed — pipeline will run eagerly");
      } else {
        INFO_LOG("CUDA graphs captured for {} pipeline buffers",
                 buffers.size());
        execute_pipeline(&warmup_packet, true);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Clear accumulator after warmup runs.
    CUDA_CHECK(
        cudaMemset(d_visibilities_accumulator, 0, sizeof(TrimmedVisibilities)));
    visibilities_has_start_seq = false;
    visibilities_missing_packets = 0;
  }

  ~LambdaGPUPipeline() {
    for (size_t i = 0; i < NR_BENCHMARKING_RUNS; ++i) {
      if (start_run[i])
        cudaEventDestroy(start_run[i]);
      if (stop_run[i])
        cudaEventDestroy(stop_run[i]);
      if (pre_corr_done[i])
        cudaEventDestroy(pre_corr_done[i]);
      if (eigen_done[i])
        cudaEventDestroy(eigen_done[i]);
    }
    if (visibilities_reset_done)
      cudaEventDestroy(visibilities_reset_done);
    if (d_visibilities_accumulator)
      cudaFree(d_visibilities_accumulator);
    if (d_subpacket_delays)
      cudaFree(d_subpacket_delays);
    if (d_gains)
      cudaFree(d_gains);
    if (d_fine_delay_phases)
      cudaFree(d_fine_delay_phases);
    if (d_stream_perm_recv)
      cudaFree(d_stream_perm_recv);
    if (d_stream_perm_pol)
      cudaFree(d_stream_perm_pol);
  }

  void set_subpacket_delays(int *delays_subpacket) override {
    subpacket_delays_ = delays_subpacket;
    CUDA_CHECK(cudaMemcpy(d_subpacket_delays, subpacket_delays_,
                          sizeof(int) * T::NR_FPGA_SOURCES, cudaMemcpyDefault));
  }

  void set_antenna_gains(std::complex<float> *gains) override {
    gains_ = gains;
    CUDA_CHECK(cudaMemcpy(d_gains, gains, sizeof(typename T::AntennaGains),
                          cudaMemcpyDefault));
    CUDA_CHECK(cudaDeviceSynchronize());
    INFO_LOG("Uploaded antenna gains to LambdaGPUPipeline");
  }

  void set_fine_delays(const float *delays_ns, double base_freq_hz,
                       double channel_bw_hz, int min_freq_ch) override {
    if constexpr (T::NR_FINE_CHANNELS > 1) {
      throw std::runtime_error(
          "set_fine_delays() is only supported when NR_FINE_CHANNELS == 1");
    }
    constexpr size_t N = NR_TIME_STEPS_FOR_CORRELATION;
    std::vector<float2> table(T::NR_FPGA_CHANNELS * T::NR_RECEIVERS * N);

    for (size_t c = 0; c < T::NR_FPGA_CHANNELS; ++c) {
      const double f_coarse =
          base_freq_hz + static_cast<double>(min_freq_ch + c) * channel_bw_hz;
      for (size_t r = 0; r < T::NR_RECEIVERS; ++r) {
        const double tau_s = static_cast<double>(delays_ns[r]) * 1e-9;
        for (size_t k = 0; k < N; ++k) {
          const long long k_signed =
              (k < N / 2) ? (long long)k : (long long)k - (long long)N;
          const double f_fine =
              f_coarse + (static_cast<double>(k_signed) / N) * channel_bw_hz;
          const double phi = -2.0 * M_PI * f_fine * tau_s;
          const size_t idx = (c * T::NR_RECEIVERS + r) * N + k;
          table[idx] = {static_cast<float>(std::cos(phi)),
                        static_cast<float>(std::sin(phi))};
        }
      }
    }
    CUDA_CHECK(cudaMemcpy(d_fine_delay_phases, table.data(),
                          sizeof(typename T::FineDelayPhases),
                          cudaMemcpyDefault));
    has_fine_delays = true;
    INFO_LOG("Uploaded fine-delay table for {} receivers, {} channels, {} bins",
             T::NR_RECEIVERS, T::NR_FPGA_CHANNELS, N);
  }

  // Upload stream reorder permutation tables.
  // Both vectors have length NR_FPGA_SOURCES * NR_RECEIVERS_PER_PACKET *
  // NR_POLARIZATIONS, indexed by canonical_recv * NR_POLARIZATIONS +
  // canonical_pol. recv_perm holds the source flat receiver index (-1 if
  // unused) and pol_perm holds the source polarization slot.
  void set_stream_permutation(const std::vector<int> &recv_perm,
                              const std::vector<int> &pol_perm) override {
    constexpr int NR_RECVS = T::NR_FPGA_SOURCES * T::NR_RECEIVERS_PER_PACKET;
    constexpr int NR_PERM = NR_RECVS * (int)T::NR_POLARIZATIONS;
    if ((int)recv_perm.size() != NR_PERM || (int)pol_perm.size() != NR_PERM)
      throw std::runtime_error(
          "set_stream_permutation: size must equal NR_FPGA_SOURCES * "
          "NR_RECEIVERS_PER_PACKET * NR_POLARIZATIONS");
    CUDA_CHECK(cudaMemcpy(d_stream_perm_recv, recv_perm.data(),
                          sizeof(int) * NR_PERM, cudaMemcpyDefault));
    CUDA_CHECK(cudaMemcpy(d_stream_perm_pol, pol_perm.data(),
                          sizeof(int) * NR_PERM, cudaMemcpyDefault));
    INFO_LOG("Uploaded stream reorder permutation");
  }

  void dump_visibilities(const uint64_t end_seq_num = 0) override {
    INFO_LOG("Dumping correlations to host...");
    int current_num_integrated_units_processed =
        num_correlation_units_integrated;
    INFO_LOG("Current num integrated units processed is {}",
             current_num_integrated_units_processed);
    for (auto &buf : buffers) {
      cudaStreamWaitEvent(buffers[0].stream, buf.accumulate_done, 0);
    }
    const int visibilities_total_packets =
        current_num_integrated_units_processed *
        visibilities_total_packets_per_block;
    size_t block_num = output_->register_visibilities_block(
        visibilities_start_seq_num, end_seq_num, visibilities_missing_packets,
        visibilities_total_packets);
    visibilities_has_start_seq = false;
    visibilities_missing_packets = 0;
    submit_visibilities_output(output_, block_num, d_visibilities_accumulator,
                               sizeof(TrimmedVisibilities), buffers[0].stream);
    CUDA_CHECK(cudaMemsetAsync(d_visibilities_accumulator, 0,
                               sizeof(TrimmedVisibilities), buffers[0].stream));
    num_correlation_units_integrated.store(0);
    cudaEventRecord(visibilities_reset_done, buffers[0].stream);
  }
};
