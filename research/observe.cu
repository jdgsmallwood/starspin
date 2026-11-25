#include "spatial/beam_steering.hpp"
#include "spatial/observing_run.hpp"

#ifndef NUMBER_BEAMS
#define NUMBER_BEAMS 1
#endif

#ifndef NR_OBSERVING_FINE_CHANNELS
#define NR_OBSERVING_FINE_CHANNELS 1
#endif

#ifndef NR_OBSERVING_FINE_CHANNEL_EDGE_TRIM
#define NR_OBSERVING_FINE_CHANNEL_EDGE_TRIM 0
#endif

void writeVectorToCSV(const std::vector<float> &times,
                      const std::string &filename) {
  std::ofstream file(filename);
  if (!file.is_open()) {
    std::cerr << "Error: Could not open file " << filename << "\n";
    return;
  }

  file << "index,time\n";

  for (size_t i = 0; i < times.size(); ++i) {
    file << i << "," << times[i] << "\n";
  }

  file.close();
  std::cout << "Data successfully written to " << filename << "\n";
}

int main(int argc, char *argv[]) {
  std::cout << "Starting....\n";
  argparse::ArgumentParser program("pipeline");
  CommonArgs args = parse_common_args(program, argc, argv);

  std::signal(SIGINT, signal_handler);

  auto logger = setup_logger(args.debug_logging);
  constexpr int num_buffers = NR_OBSERVING_BUFFERS;
  constexpr int nr_fpga_sources = NR_OBSERVING_FPGA_SOURCES;
  constexpr size_t num_packet_buffers = 24;
  constexpr int num_lambda_channels = NR_OBSERVING_CHANNELS;
  constexpr int nr_lambda_polarizations = 2;
  constexpr int nr_lambda_receivers_per_packet =
      NR_OBSERVING_RECEIVERS_PER_PACKET;
  constexpr int nr_lambda_receivers =
      nr_lambda_receivers_per_packet * nr_fpga_sources;
  constexpr int nr_lambda_padded_receivers = NR_OBSERVING_PADDED_RECEIVERS;
  constexpr int nr_lambda_padded_receivers_per_block =
      NR_OBSERVING_PADDED_RECEIVERS_PER_BLOCK;
  constexpr int nr_lambda_beams = NUMBER_BEAMS;
  constexpr int nr_lambda_time_steps_per_packet = 64;
  constexpr int nr_lambda_packets_for_correlation =
      NR_OBSERVING_PACKETS_FOR_CORRELATION; // 256
  constexpr int nr_correlation_blocks_to_integrate =
      NR_OBSERVING_CORRELATION_BLOCKS_TO_INTEGRATE; // 56
  constexpr int num_lambda_fine_channels = NR_OBSERVING_FINE_CHANNELS;
  constexpr int num_lambda_fine_channel_edge_trim =
      NR_OBSERVING_FINE_CHANNEL_EDGE_TRIM;
  using Config = LambdaConfig<
      num_lambda_channels, nr_fpga_sources, nr_lambda_time_steps_per_packet,
      nr_lambda_receivers, nr_lambda_polarizations,
      nr_lambda_receivers_per_packet, nr_lambda_packets_for_correlation,
      nr_lambda_beams, nr_lambda_padded_receivers,
      nr_lambda_padded_receivers_per_block, nr_correlation_blocks_to_integrate,
      true, 256, num_lambda_fine_channels, num_lambda_fine_channel_edge_trim>;

  if (args.fpga_id_vec.size() != nr_fpga_sources ||
      args.fpga_ids.size() != nr_fpga_sources) {
    throw std::runtime_error("The number of network interfaces does not match "
                             "number of FPGA sources.");
  }
  auto fpga_delays = build_fpga_delay_array<nr_fpga_sources>(args, true);

  auto gains = get_gains_structure<Config>(args);
  const bool use_canonical = !args.canonical_recv_perm.empty();
  const auto &active_mapping =
      use_canonical ? args.canonical_antenna_mapping : args.antenna_mapping;
  ProcessorState<Config, num_packet_buffers, DEFAULT_PACKET_RING_BUFFER_SIZE>
      state(nr_lambda_packets_for_correlation, nr_lambda_time_steps_per_packet,
            args.min_freq_channel, fpga_delays, args.fpga_ids,
            args.packet_format);

  if (!program.is_used("-v")) {
    args.output_filename =
        make_default_filename("visibilities", args.min_freq_channel,
                              num_lambda_channels, args.fpga_id_vec);
  }
  write_stream_mapping_csv(args, audit_sidecar_filename(args.output_filename),
                           nr_lambda_receivers_per_packet,
                           nr_lambda_polarizations);
  HighFive::File vis_file(args.output_filename, HighFive::File::Truncate);
  write_hdf5_run_audit(vis_file, args, argc, argv,
                       nr_lambda_receivers_per_packet, nr_lambda_polarizations);
  auto beam_writer = nullptr;

  auto vis_writer =
      std::make_unique<HDF5VisibilitiesWriter<Config::VisibilitiesOutputType>>(
          vis_file, args.min_freq_channel,
          args.min_freq_channel + Config::NR_CHANNELS - 1, &active_mapping, 100,
          0, use_canonical);

  // RedisBeamFFTWriter feeds the whole-band post-beamform FFT/bandpass path,
  // which LambdaGPUPipeline permanently skips once fine channelization is
  // active (see execute_pipeline's NR_FINE_CHANNELS==1 gate) -- spectral
  // resolution then comes from the fine-channelized beam output directly. Skip
  // constructing (and provisioning Redis keys for) a writer that would
  // otherwise never receive data.
  std::unique_ptr<FFTWriter<Config::FFTOutputType>> fft_writer;
  if constexpr (Config::NR_FINE_CHANNELS == 1) {
    fft_writer = std::make_unique<RedisBeamFFTWriter<Config::FFTOutputType>>(
        num_lambda_channels, nr_lambda_beams, nr_lambda_polarizations, "", 100,
        args.redis_channels_per_write);
  } else {
    std::cout
        << "Skipping RedisBeamFFTWriter: whole-band FFT/bandpass output is "
           "unavailable with fine channelization enabled "
           "(NR_OBSERVING_FINE_CHANNELS > 1)"
        << std::endl;
  }

  auto output = std::make_shared<BufferedOutput<Config>>(
      std::move(beam_writer), std::move(vis_writer), nullptr,
      std::move(fft_writer));

  BeamWeightsT<Config> h_weights;

  for (auto i = 0; i < num_lambda_channels; ++i) {
    for (auto j = 0; j < nr_lambda_receivers; ++j) {
      // Null inputs -- receivers mapped to a negative antenna ID (-100 in
      // AntennaMapRegistry, FPGA streams with no antenna connected) -- get
      // zero weight so their noise is never summed into a beam. This covers
      // the unsteered case; when steering is active, compute_steering_weights
      // zeroes them the same way on the first refresh.
      const auto mapping_it = active_mapping.find(j);
      const bool null_input =
          mapping_it != active_mapping.end() && mapping_it->second < 0;
      const __half amplitude = __float2half(null_input ? 0.0f : 1.0f);
      for (auto k = 0; k < nr_lambda_beams; ++k) {
        for (auto l = 0; l < nr_lambda_polarizations; ++l) {
          h_weights.weights[i][l][k][j] =
              std::complex<__half>(amplitude, __float2half(0.0f));
        }
      }
    }
  }

  const bool fold_calibration_into_steering =
      !args.beam_targets.empty() && args.apply_gains;
  auto beam_steering =
      make_beam_steering<Config>(args, num_buffers, active_mapping);

  const int integration_blocks = args.nr_integration_blocks > 0
                                     ? args.nr_integration_blocks
                                     : nr_correlation_blocks_to_integrate;

  LambdaGPUPipeline<Config> pipeline(
      num_buffers, &h_weights, std::move(beam_steering), integration_blocks);

  state.set_pipeline(&pipeline);
  pipeline.set_state(&state);
  pipeline.set_output(output);
  if (use_canonical)
    pipeline.set_stream_permutation(args.canonical_recv_perm,
                                    args.canonical_pol_perm);
  if (args.apply_gains) {
    if (fold_calibration_into_steering) {
      std::cout << "Folding calibration gains into synthesized steering "
                   "weights (skipping separate ingest-time application via "
                   "set_antenna_gains to avoid double-applying)"
                << std::endl;
    } else {
      std::cout << "Applying gains as -a is selected!" << std::endl;
      pipeline.set_antenna_gains((std::complex<float> *)gains.data());
    }
  } else {
    std::cout << "Not applying gains as -a is not selected" << std::endl;
  }

  if (!args.fine_delays_filename.empty()) {
    if constexpr (Config::NR_FINE_CHANNELS > 1) {
      std::cerr << "--fine-delays is not supported with fine channelization "
                   "enabled (NR_OBSERVING_FINE_CHANNELS > 1) -- gpu-filter's "
                   "own per-antenna delay compensation replaces the retired "
                   "apply_fine_delay_correction() mechanism (not yet wired "
                   "up); rebuild with NR_OBSERVING_FINE_CHANNELS=1 or drop "
                   "--fine-delays."
                << std::endl;
      return 1;
    } else {
      auto fine_delays = get_fine_delays_structure<Config>(args);
      pipeline.set_fine_delays(
          fine_delays.data(), args.frequency_plan.base_frequency_hz,
          args.frequency_plan.channel_bandwidth_hz, args.min_freq_channel);
    }
  }

  auto capture = make_packet_captures(args);
  ObservingRun run(state, pipeline, output, capture, args);
  INFO_LOG("Ring buffer size: {} packets\n", DEFAULT_PACKET_RING_BUFFER_SIZE);
  INFO_LOG("Starting threads....");
  run.start();
  std::cout << "Setup completed. Ready to receive!" << std::endl;
  monitor_app_stats(state, capture, args);

  INFO_LOG("\nShutting down...\n");
  std::cout << "Shutting down...\n";
  run.finish();

  std::vector<float> run_timings;
  run_timings.reserve(pipeline.NR_BENCHMARKING_RUNS);
  for (auto i = 0; i < pipeline.NR_BENCHMARKING_RUNS; ++i) {
    float ms;
    cudaEventElapsedTime(&ms, pipeline.start_run[i], pipeline.stop_run[i]);
    if (ms != 0.0f) {
      run_timings.push_back(ms);
    };
  }
  writeVectorToCSV(run_timings, "output_timings.csv");
  FLUSH_LOG();
  spdlog::shutdown();
  std::cout << "Shutdown complete.\n";
  return 0;
}
