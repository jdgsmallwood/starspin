#include "spatial/stream_file.hpp"
#include "spatial/common.hpp"
#include "spatial/observing_run.hpp"

#ifndef NR_OBSERVING_FINE_CHANNELS
#define NR_OBSERVING_FINE_CHANNELS 1
#endif

#ifndef NR_OBSERVING_FINE_CHANNEL_EDGE_TRIM
#define NR_OBSERVING_FINE_CHANNEL_EDGE_TRIM 0
#endif

int main(int argc, char *argv[]) {
  argparse::ArgumentParser program("get_projection_matrix");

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
  constexpr int nr_lambda_beams = 1;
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
      true, 128, num_lambda_fine_channels, num_lambda_fine_channel_edge_trim>;

  if (args.fpga_id_vec.size() != nr_fpga_sources ||
      args.fpga_ids.size() != nr_fpga_sources) {
    throw std::runtime_error("The number of network interfaces does not match "
                             "number of FPGA sources.");
  }

  auto fpga_delays = build_fpga_delay_array<nr_fpga_sources>(args);
  ProcessorState<Config, num_packet_buffers, DEFAULT_PACKET_RING_BUFFER_SIZE>
      state(nr_lambda_packets_for_correlation, nr_lambda_time_steps_per_packet,
            args.min_freq_channel, fpga_delays, args.fpga_ids,
            args.packet_format);

  if (!program.is_used("-v")) {
    args.output_filename =
        make_default_filename("projection_eigenvectors", args.min_freq_channel,
                              num_lambda_channels, args.fpga_id_vec);
  }
  HighFive::File output_file_(
      args.output_filename, HighFive::File::Truncate,
      spatial::stream_file_access(args.output_filename));
  std::cout << "Creating Projection Writer" << std::endl;
  auto projection_writer = std::make_unique<HDF5ProjectionEigenWriter<
      Config::EigenvalueOutputType, Config::EigenvectorOutputType>>(
      output_file_);

  std::cout << "Creating Output Handler\n";
  auto output = std::make_shared<BufferedOutput<Config>>(
      nullptr, nullptr, std::move(projection_writer), nullptr);

  std::cout << "Initializing pipeline...\n";
  LambdaProjectionPipeline<Config, 3, 4> pipeline(num_buffers);

  state.set_pipeline(&pipeline);
  pipeline.set_state(&state);
  pipeline.set_output(output);
  if (!args.canonical_recv_perm.empty())
    pipeline.set_stream_permutation(args.canonical_recv_perm,
                                    args.canonical_pol_perm);
  std::cout << "Initializing packet capture...\n";
  auto capture = make_packet_captures(args);
  ObservingRun run(state, pipeline, output, capture, args);
  INFO_LOG("Ring buffer size: {} packets\n", DEFAULT_PACKET_RING_BUFFER_SIZE);
  std::cout << "Starting threads...\n";
  run.start();

  std::cout << "Setup completed. Ready to receive!" << std::endl;
  monitor_app_stats(state, capture, args);

  INFO_LOG("\nShutting down...\n");
  std::cout << "Shutting down...\n";
  run.finish();

  FLUSH_LOG();
  spdlog::shutdown();
  std::cout << "Shutdown complete.\n";
  return 0;
}
