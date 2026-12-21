// Direct-to-disk diagnostic for eight LAMBDA coarse channels.
#include "pack_fine.cuh"
#include "spatial/observing_run.hpp"
#include <chrono>

namespace {
using Geometry =
    LambdaConfig<8, 4, 64, 40, 2, 10, NR_OBSERVING_PACKETS_FOR_CORRELATION, 1,
                 40, 16, 1, true, 256, 32, 2, 40, 1>;
constexpr uint64_t sample_interval_ns = 1080;
constexpr size_t packets = Geometry::NR_PACKETS_FOR_CORRELATION;
constexpr size_t packet_buffers = NR_VOLTAGE_PACKET_BUFFERS;
static_assert(NR_VOLTAGE_PACKET_BUFFERS >= 4);
// Reserve the active assembly slot and a spare so the next handoff can
// detect overflow without first waiting for a buffer to be recycled.
constexpr size_t writer_capacity = packet_buffers - 2;

// The assembler window is nominal. Preserve the actual counter on every
// packet, including the fractional-sample epoch phase of CODIF headers.
struct Config : Geometry {
  struct PacketFinalDataType : Geometry::PacketFinalDataType {
    uint64_t timing[8][packets + 2][4][2]{};
    void record_packet_time(size_t ch, size_t p, size_t f,
                            const ProcessedPacketType &packet) {
      auto &stamp = timing[ch][p][f];
      stamp[0] = packet.sample_count;
      stamp[1] = UINT64_MAX;
      if (const auto *h = packet.codif_header) {
        const uint64_t seconds = codif::epoch_seconds(h[8]) + codif::u32(h + 4);
        stamp[1] = seconds * 1000000000ULL +
                   codif::u32(h) * 64ULL * sample_interval_ns;
      }
    }
  };
};

#include "voltage_channelizer.cuh"

std::vector<int> connected_streams(const CommonArgs &args) {
  std::vector<int> streams;
  for (int raw = 0; raw < 80; ++raw) {
    if (!args.stream_antenna_map_filename.empty()) {
      const auto it = args.raw_stream_antenna_mapping.find(raw);
      if (it == args.raw_stream_antenna_mapping.end() || it->second < 0)
        continue;
    }
    streams.push_back(raw);
  }
  if (streams.empty())
    throw std::runtime_error(
        "No connected voltage streams in selected FPGA map");
  return streams;
}

// Extend only the block axis and chunk multidimensional datasets by coarse
// channel.
template <typename T>
HighFive::DataSet make_dataset(HighFive::File &file, const char *name,
                               std::vector<size_t> chunk, const char *axes) {
  auto dims = chunk;
  dims[0] = 0;
  auto limits = dims;
  limits[0] = HighFive::DataSpace::UNLIMITED;
  if (dims.size() > 1)
    dims[1] = limits[1] = Config::NR_FPGA_CHANNELS;
  HighFive::DataSetCreateProps props;
  props.add(
      HighFive::Chunking(std::vector<hsize_t>(chunk.begin(), chunk.end())));
  HighFive::DataSet dataset =
      file.createDataSet<T>(name, HighFive::DataSpace(dims, limits), props);
  dataset.createAttribute<std::string>("axes", std::string(axes));
  return dataset;
}

class VoltageRecorder final : public GPUPipeline {
public:
  VoltageRecorder(HighFive::File &file, const std::vector<int> &streams)
      : channelizer(streams), columns(streams.size()),
        iq(make_dataset<int8_t>(file, "iq", {1, 1, ticks, columns, bins, 2},
                                "block,coarse,fine_time,stream,fine_bin,iq")),
        scales(make_dataset<float>(file, "scale",
                                   {1, 1, ticks / scale_ticks, columns},
                                   "block,coarse,fine_time_group,stream")),
        fine_valid(make_dataset<uint8_t>(file, "fine_valid", {1, 1, ticks, 4},
                                         "block,coarse,fine_time,fpga")),
        arrivals(make_dataset<uint8_t>(file, "arrived", {1, 1, packets, 4},
                                       "block,coarse,packet,fpga")),
        timing(make_dataset<uint64_t>(
            file, "packet_time", {1, 1, packets, 4, 2},
            "block,coarse,packet,fpga,counter_or_codif_ns")),
        seq(make_dataset<uint64_t>(file, "first_sample", {1}, "block")),
        committed(
            file.createAttribute<uint64_t>("blocks_written", uint64_t{0})) {}

  void execute_pipeline(FinalPacketData *data, bool dummy = false) override {
    if (dummy)
      return;
    std::lock_guard<std::mutex> lock(mutex);
    if (outstanding >= writer_capacity || stopping) {
      if (!stopping) {
        std::cerr << "Voltage writer queue full; stopping input and waiting "
                     "for accepted writes.\n";
        overflow = true;
        stopping = true;
        running = false;
        state_->running = false;
      }
      state_->release_buffer(data->buffer_index);
      ready.notify_one();
      return;
    }
    pending.push(static_cast<Config::PacketFinalDataType *>(data));
    ++outstanding;
    peak = std::max(peak, outstanding);
    ready.notify_one();
  }

  void start_writer() {
    writer = std::thread([this] { write_loop(); });
  }
  void dump_visibilities(uint64_t = 0) override { finish_writer(); }
  ~VoltageRecorder() { finish_writer(); }

  bool queue_overflow() const { return overflow; }

  void report() {
    std::unique_lock<std::mutex> lock(mutex);
    const auto queued = outstanding;
    const auto high = peak;
    const auto saved = blocks;
    const auto totals = timing_stats;
    lock.unlock();
    const double bytes =
        channelizer.iq.size() * sizeof(char2) +
        channelizer.scales.size() * sizeof(float) + 8 * ticks * 4 +
        8 * packets * 4 * (1 + 2 * sizeof(uint64_t)) + sizeof(uint64_t);
    const double seconds =
        std::chrono::duration<double>(totals.last - totals.first).count();
    std::cout << "Voltage writer: queue=" << queued << "/" << writer_capacity
              << " peak=" << high << " blocks=" << saved
              << " MB/s=" << (seconds > 0 ? saved * bytes / 1e6 / seconds : 0)
              << " max_block_ms=" << totals.max_block_ms
              << " max_channelize_ms=" << totals.max_channelize_ms
              << " max_output_ms=" << totals.max_output_ms << std::endl;
  }

  void check() const {
    if (error)
      std::rethrow_exception(error);
    if (overflow)
      throw std::runtime_error(
          "Disk writer queue exhausted; recording stopped after " +
          std::to_string(blocks) + " saved blocks");
    if (!blocks)
      throw std::runtime_error("No complete voltage block written");
  }

private:
  using Clock = std::chrono::steady_clock;
  struct WriterTiming {
    Clock::time_point first{}, last{};
    double max_block_ms = 0, max_channelize_ms = 0, max_output_ms = 0;
  } timing_stats;
  std::mutex mutex;
  std::condition_variable ready;
  std::queue<Config::PacketFinalDataType *> pending;
  size_t outstanding = 0, peak = 0;
  bool stopping = false, overflow = false;
  std::thread writer;

  void finish_writer() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stopping = true;
    }
    ready.notify_one();
    if (writer.joinable())
      writer.join();
  }

  void write_loop() {
    for (;;) {
      std::unique_lock<std::mutex> lock(mutex);
      ready.wait(lock, [&] { return stopping || !pending.empty(); });
      if (pending.empty())
        return;
      auto *data = pending.front();
      pending.pop();
      lock.unlock();
      if (!error) {
        try {
          append(*data);
        } catch (...) {
          error = std::current_exception();
          lock.lock();
          stopping = true;
          running = false;
          state_->running = false;
          lock.unlock();
        }
      }
      lock.lock();
      --outstanding;
      state_->release_buffer(data->buffer_index);
    }
  }

  static void extend(HighFive::DataSet &dataset, size_t n) {
    auto dims = dataset.getDimensions();
    dims[0] = n;
    dataset.resize(dims);
  }

  void append(Config::PacketFinalDataType &data) {
    static_assert(sizeof(Config::Sample) == 2);
    const auto start = Clock::now();
    extend(iq, blocks + 1);
    extend(scales, blocks + 1);
    extend(arrivals, blocks + 1);
    extend(timing, blocks + 1);
    extend(fine_valid, blocks + 1);
    std::array<uint8_t, 8 * ticks * 4> valid;
    for (size_t ch = 0; ch < 8; ++ch) {
      std::array<uint8_t, packets * 4> mask;
      for (size_t p = 0; p < packets; ++p) {
        for (size_t f = 0; f < 4; ++f) {
          const bool arrived = (*data.arrivals)[ch][p + 1][f];
          mask[p * 4 + f] = arrived;
          auto &stamp = data.timing[ch][p + 1][f];
          auto &last = previous[ch][f];
          auto &run = consecutive[ch][f];
          if (!arrived) {
            stamp[0] = stamp[1] = UINT64_MAX;
          }
          if (!arrived || stamp[0] != last[0] + 64 ||
              ((stamp[1] != UINT64_MAX || last[1] != UINT64_MAX) &&
               (last[1] == UINT64_MAX ||
                stamp[1] != last[1] + 64 * sample_interval_ns)))
            run = 0;
          for (size_t half = 0; half < 2; ++half) {
            if (arrived && run < Filter::NR_TAPS)
              ++run;
            valid[(ch * ticks + p * 2 + half) * 4 + f] = run == Filter::NR_TAPS;
          }
          last = {stamp[0], stamp[1]};
        }
      }
      timing.select({blocks, ch, 0, 0, 0}, {1, 1, packets, 4, 2})
          .write_raw(&data.timing[ch][1][0][0]);
      arrivals.select({blocks, ch, 0, 0}, {1, 1, packets, 4})
          .write_raw(mask.data());
    }
    const auto gpu_start = Clock::now();
    channelizer.process(data, valid.data());
    const auto output_start = Clock::now();
    iq.select({blocks, 0, 0, 0, 0, 0}, {1, 8, ticks, columns, bins, 2})
        .write_raw(reinterpret_cast<const int8_t *>(channelizer.iq.data()));
    scales.select({blocks, 0, 0, 0}, {1, 8, ticks / scale_ticks, columns})
        .write_raw(channelizer.scales.data());
    fine_valid.select({blocks, 0, 0, 0}, {1, 8, ticks, 4})
        .write_raw(valid.data());
    extend(seq, blocks + 1);
    seq.select({blocks}, {1}).write_raw(&data.start_seq_id);
    committed.write(uint64_t(blocks + 1));
    const auto end = Clock::now();
    using Milliseconds = std::chrono::duration<double, std::milli>;
    std::lock_guard<std::mutex> lock(mutex);
    if (!blocks)
      timing_stats.first = start;
    timing_stats.last = end;
    timing_stats.max_block_ms =
        std::max(timing_stats.max_block_ms, Milliseconds(end - start).count());
    timing_stats.max_channelize_ms =
        std::max(timing_stats.max_channelize_ms,
                 Milliseconds(output_start - gpu_start).count());
    timing_stats.max_output_ms = std::max(
        timing_stats.max_output_ms, Milliseconds(end - output_start).count());
    ++blocks;
  }

  VoltageChannelizer channelizer;
  size_t columns;
  std::array<uint64_t, 2> previous[8][4]{};
  unsigned consecutive[8][4]{};
  HighFive::DataSet iq, scales, fine_valid, arrivals, timing, seq;
  HighFive::Attribute committed;
  size_t blocks = 0;
  std::exception_ptr error;
};
} // namespace

int main(int argc, char **argv) {
  try {
    argparse::ArgumentParser program("record_voltages_4_8");
    std::string anchor_path;
    program.add_argument("--utc-anchor")
        .help("Legacy FPGA clock reference JSON for this boot: fpga_id, "
              "sample_count, unix_ns")
        .store_into(anchor_path);
    auto args = parse_common_args(program, argc, argv, false);
    if (!program.is_used("-v"))
      throw std::runtime_error("Specify a new HDF5 voltage file with -v");
    auto delays = build_fpga_delay_array<4>(args, true);
    for (int id : args.fpga_id_vec)
      if (!args.fpga_delays.count(id))
        throw std::runtime_error("Missing delay for FPGA " +
                                 std::to_string(id));
    json anchor;
    if (!anchor_path.empty()) {
      std::ifstream(anchor_path) >> anchor;
      if (!anchor.at("fpga_id").is_number_unsigned() ||
          anchor.at("fpga_id").get<uint64_t>() > 255 ||
          !args.fpga_ids.count(anchor.at("fpga_id").get<int>()) ||
          !anchor.at("sample_count").is_number_unsigned() ||
          !anchor.at("unix_ns").is_number_unsigned())
        throw std::runtime_error("Invalid UTC anchor for selected FPGAs");
    }
    const auto streams = connected_streams(args);
    std::signal(SIGINT, signal_handler);
    auto logger = setup_logger(args.debug_logging);
    ProcessorState<Config, packet_buffers, DEFAULT_PACKET_RING_BUFFER_SIZE,
                   NR_OBSERVING_PACKET_WORKER_THREADS>
        state(packets, 64, args.min_freq_channel, delays, args.fpga_ids,
              args.packet_format);
    HighFive::File file(args.output_filename, HighFive::File::Excl);
    write_hdf5_run_audit(file, args, argc, argv, 10, 2);
    if (!anchor.is_null())
      file.createAttribute<std::string>("utc_anchor_json", anchor.dump());
    auto finished = file.createAttribute<int>("finished", 0);
    file.createAttribute<uint64_t>("writer_capacity", writer_capacity);
    file.createAttribute<int>("first_coarse_channel", args.min_freq_channel);
    file.createAttribute<std::string>("format",
                                      std::string("lambda-fine-iq-v1"));
    std::vector<int64_t> whole, residual;
    for (auto delay : delays) {
      const auto split = nearest_multiple(delay, 64);
      whole.push_back(split.closest);
      residual.push_back(split.remainder);
    }
    file.createDataSet("packet_delay_samples", whole);
    file.createDataSet("residual_delay_samples", residual);
    file.createAttribute<uint64_t>("sample_interval_ns", sample_interval_ns);
    file.createAttribute<uint64_t>("fine_sample_interval_ns",
                                   32 * sample_interval_ns);
    // The FIR centre is 224.5 input samples before the current 32-sample group.
    file.createAttribute<int64_t>("fine_centre_offset_ns", -242460);
    file.createAttribute<int>("fine_ticks_per_scale", scale_ticks);
    file.createDataSet("raw_stream_index", streams);
    std::vector<int> raw_bins;
    std::vector<double> frequencies;
    auto plan = args.frequency_plan;
    if (plan.channel_bandwidth_hz == 0)
      plan.channel_bandwidth_hz = 781250.0;
    for (size_t j = 0; j < 8 * bins; ++j) {
      if (j < bins)
        raw_bins.push_back(j + 3);
      frequencies.push_back(processing_channel_to_frequency_hz(
          j, args.min_freq_channel, plan, 32, 2, 27.0, 1));
    }
    file.createDataSet("raw_fine_bin", raw_bins);
    file.createDataSet("frequency_hz", frequencies);
    VoltageRecorder recorder(file, streams);
    state.synchronous_pipeline = true;
    state.set_pipeline(&recorder);
    recorder.set_state(&state);
    auto output = std::make_shared<BufferedOutput<Config>>(nullptr, nullptr,
                                                           nullptr, nullptr);
    auto capture = make_packet_captures(args);
    ObservingRun run(state, recorder, output, capture, args);
    recorder.start_writer();
    run.start();
    monitor_app_stats(state, capture, args, [&] { recorder.report(); });
    run.finish();
    recorder.report();
    file.createAttribute<uint64_t>("packets_received",
                                   state.packets_received.load());
    file.createAttribute<uint64_t>("nic_drops",
                                   get_total_capture_drops(capture));
    file.createAttribute<int>("writer_overflow", recorder.queue_overflow());
    file.flush();
    recorder.check();
    finished.write(1);
    file.flush();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Voltage recording failed: " << error.what() << '\n';
    return 1;
  }
}
