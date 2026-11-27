// Direct-to-disk diagnostic for eight LAMBDA coarse channels.
#include "spatial/observing_run.hpp"

namespace {
using Geometry =
    LambdaConfig<8, 4, 64, 40, 2, 10, NR_OBSERVING_PACKETS_FOR_CORRELATION, 1,
                 40, 16, 1, true>;
constexpr uint64_t sample_interval_ns = 1080;
constexpr size_t packets = Geometry::NR_PACKETS_FOR_CORRELATION;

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

// Extend only the block axis. Each channel in a block can be copied directly
// from the assembler, skipping its two duplicate guard packets.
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
  explicit VoltageRecorder(HighFive::File &file)
      : iq(make_dataset<int8_t>(
            file, "iq", {1, 1, packets, 4, 64, 10, 2, 2},
            "block,coarse,packet,fpga,time,receiver,pol,iq")),
        scales(make_dataset<int16_t>(file, "scale", {1, 1, packets, 4, 10, 2},
                                     "block,coarse,packet,fpga,receiver,pol")),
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
    // Leave one assembler slot free so the capture thread can observe a full
    // writer queue without first blocking while waiting for a recycled slot.
    if (outstanding >= NR_OBSERVING_PACKET_BUFFERS - 2 || stopping) {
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
    ready.notify_one();
  }

  void start_writer() {
    writer = std::thread([this] { write_loop(); });
  }
  void dump_visibilities(uint64_t = 0) override { finish_writer(); }
  ~VoltageRecorder() { finish_writer(); }

  bool queue_overflow() const { return overflow; }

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
  static_assert(NR_OBSERVING_PACKET_BUFFERS >= 4);
  std::mutex mutex;
  std::condition_variable ready;
  std::queue<Config::PacketFinalDataType *> pending;
  size_t outstanding = 0;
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
    extend(iq, blocks + 1);
    extend(scales, blocks + 1);
    extend(arrivals, blocks + 1);
    extend(timing, blocks + 1);
    for (size_t ch = 0; ch < Config::NR_FPGA_CHANNELS; ++ch) {
      // Missing slots in a recycled buffer can still contain earlier IQ.
      // Clear only those slots; preserve genuine zero-valued samples.
      std::array<uint8_t, packets * 4> mask;
      for (size_t p = 0; p < packets; ++p) {
        for (size_t f = 0; f < 4; ++f) {
          const bool valid = (*data.arrivals)[ch][p + 1][f];
          mask[p * 4 + f] = valid;
          if (!valid) {
            data.timing[ch][p + 1][f][0] = UINT64_MAX;
            data.timing[ch][p + 1][f][1] = UINT64_MAX;
            auto &slot = (*data.samples)[ch][p + 1][f];
            std::memset(static_cast<void *>(&slot), 0, sizeof(slot));
          }
        }
      }
      iq.select({blocks, ch, 0, 0, 0, 0, 0, 0},
                {1, 1, packets, 4, 64, 10, 2, 2})
          .write_raw(reinterpret_cast<const int8_t *>(&(*data.samples)[ch][1]));
      scales.select({blocks, ch, 0, 0, 0, 0}, {1, 1, packets, 4, 10, 2})
          .write_raw(&(*data.scales)[ch][1][0][0]);
      timing.select({blocks, ch, 0, 0, 0}, {1, 1, packets, 4, 2})
          .write_raw(&data.timing[ch][1][0][0]);
      arrivals.select({blocks, ch, 0, 0}, {1, 1, packets, 4})
          .write_raw(mask.data());
    }
    extend(seq, blocks + 1);
    seq.select({blocks}, {1}).write_raw(&data.start_seq_id);
    committed.write(uint64_t(blocks + 1));
    ++blocks;
  }

  HighFive::DataSet iq, scales, arrivals, timing, seq;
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
    if (args.capture_backend == "ibverbs-gpudirect")
      throw std::runtime_error("Voltage recording requires host-memory input");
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
    std::signal(SIGINT, signal_handler);
    auto logger = setup_logger(args.debug_logging);
    ProcessorState<Config, NR_OBSERVING_PACKET_BUFFERS,
                   DEFAULT_PACKET_RING_BUFFER_SIZE,
                   NR_OBSERVING_PACKET_WORKER_THREADS>
        state(packets, 64, args.min_freq_channel, delays, args.fpga_ids,
              args.packet_format);
    HighFive::File file(args.output_filename, HighFive::File::Excl);
    write_hdf5_run_audit(file, args, argc, argv, 10, 2);
    if (!anchor.is_null())
      file.createAttribute<std::string>("utc_anchor_json", anchor.dump());
    auto finished = file.createAttribute<int>("finished", 0);
    file.createAttribute<int>("first_coarse_channel", args.min_freq_channel);
    file.createAttribute<std::string>("format",
                                      std::string("lambda-coarse-iq-v1"));
    std::vector<int64_t> whole, residual;
    for (auto delay : delays) {
      const auto split = nearest_multiple(delay, 64);
      whole.push_back(split.closest);
      residual.push_back(split.remainder);
    }
    file.createDataSet("packet_delay_samples", whole);
    file.createDataSet("residual_delay_samples", residual);
    file.createAttribute<uint64_t>("sample_interval_ns", sample_interval_ns);
    VoltageRecorder recorder(file);
    state.synchronous_pipeline = true;
    state.set_pipeline(&recorder);
    recorder.set_state(&state);
    auto output = std::make_shared<BufferedOutput<Config>>(nullptr, nullptr,
                                                           nullptr, nullptr);
    auto capture = make_packet_captures(args);
    ObservingRun run(state, recorder, output, capture, args);
    recorder.start_writer();
    run.start();
    monitor_app_stats(state, capture, args);
    run.finish();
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
