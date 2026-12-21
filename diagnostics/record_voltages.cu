// Direct-to-disk diagnostic for eight LAMBDA coarse channels.
#include "pack_fine.cuh"
#include "spatial/observing_run.hpp"
#include "spatial/stream_file.hpp"
#include "spatial/transfer_buffer.hpp"
#include "voltage_raw.hpp"
#include <chrono>
#include <deque>
#include <string_view>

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
  // Every committed block overwrites all I/Q chunks, including invalid
  // samples. Readers must ignore any unfinished tail beyond blocks_written.
  if (std::string_view(name) == "iq" &&
      H5Pset_fill_time(props.getId(), H5D_FILL_TIME_NEVER) < 0)
    throw std::runtime_error("Cannot disable HDF5 fill for voltage I/Q");
  HighFive::DataSet dataset =
      file.createDataSet<T>(name, HighFive::DataSpace(dims, limits), props);
  dataset.createAttribute<std::string>("axes", std::string(axes));
  return dataset;
}

class VoltageRecorder final : public GPUPipeline {
public:
  VoltageRecorder(HighFive::File &file, const std::vector<int> &streams,
                  const std::string &raw_metadata)
      : columns(streams.size()),
        channelizer(streams), slots{Slot(columns), Slot(columns)},
        committed(
            file.createAttribute<uint64_t>("blocks_written", uint64_t{0})) {
    const bool thp = std::all_of(slots.begin(), slots.end(), [](const auto &s) {
      return s.output.iq.huge_pages() && s.output.scales.huge_pages();
    });
    file.createAttribute<int>("output_huge_pages", int(thp));
    std::cout << "Voltage output buffers: "
              << (thp ? "CUDA registered THP" : "CUDA pinned, THP unconfirmed")
              << std::endl;
    if (!raw_metadata.empty()) {
      raw = std::make_unique<voltage_recording::RawOutput>(raw_metadata, file,
                                                           ticks, columns);
      return;
    }
    iq = make_dataset<int8_t>(file, "iq", {1, 1, ticks, columns, bins, 2},
                              "block,coarse,fine_time,stream,fine_bin,iq");
    scales =
        make_dataset<float>(file, "scale", {1, 1, ticks / scale_ticks, columns},
                            "block,coarse,fine_time_group,stream");
    fine_valid = make_dataset<uint8_t>(file, "fine_valid", {1, 1, ticks, 4},
                                       "block,coarse,fine_time,fpga");
    arrivals = make_dataset<uint8_t>(file, "arrived", {1, 1, packets, 4},
                                     "block,coarse,packet,fpga");
    timing =
        make_dataset<uint64_t>(file, "packet_time", {1, 1, packets, 4, 2},
                               "block,coarse,packet,fpga,counter_or_codif_ns");
    seq = make_dataset<uint64_t>(file, "first_sample", {1}, "block");
  }

  void sync_output() {
    if (raw)
      raw->finish();
  }

  void execute_pipeline(FinalPacketData *data, bool dummy = false) override {
    if (dummy)
      return;
    std::lock_guard<std::mutex> lock(mutex);
    if (pending.size() >= writer_capacity || stopping) {
      if (!stopping) {
        std::cerr << "Voltage writer queue full; stopping input and waiting "
                     "for accepted writes.\n";
        overflow = true;
        stopping = true;
        running = false;
        state_->running = false;
      }
      state_->release_buffer(data->buffer_index);
      changed.notify_all();
      return;
    }
    pending.push_back(static_cast<Config::PacketFinalDataType *>(data));
    peak = std::max(peak, pending.size());
    changed.notify_all();
  }

  void start_writer() {
    writer = std::thread(&VoltageRecorder::run_stage, this,
                         &VoltageRecorder::write_loop);
    producer = std::thread(&VoltageRecorder::run_stage, this,
                           &VoltageRecorder::channelize_loop);
  }
  void dump_visibilities(uint64_t = 0) override { finish_writer(); }
  ~VoltageRecorder() { finish_writer(); }

  bool queue_overflow() const { return overflow; }

  void report() {
    std::unique_lock<std::mutex> lock(mutex);
    const auto queued = pending.size();
    const auto high = peak;
    const auto saved = blocks;
    const auto totals = timing_stats;
    lock.unlock();
    const double bytes =
        slots[0].output.iq.size() * sizeof(char2) +
        slots[0].output.scales.size() * sizeof(float) + 8 * ticks * 4 +
        8 * packets * 4 * (1 + 2 * sizeof(uint64_t)) + sizeof(uint64_t);
    const double seconds =
        std::chrono::duration<double>(totals.last - totals.first).count();
    std::cout << "Voltage writer: queue=" << queued << "/" << writer_capacity
              << " peak=" << high << " blocks=" << saved
              << " MB/s=" << (seconds > 0 ? saved * bytes / 1e6 / seconds : 0)
              << " max_block_ms=" << totals.max_block_ms
              << " max_channelize_ms=" << totals.max_channelize_ms
              << " max_output_ms=" << totals.max_output_ms
              << " avg_channelize_ms="
              << (saved ? totals.channelize_ms / saved : 0)
              << " avg_output_ms=" << (saved ? totals.output_ms / saved : 0)
              << " avg_iq_ms=" << (saved ? totals.iq_ms / saved : 0)
              << " overlap_blocks=" << totals.overlap_blocks << std::endl;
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
  using Milliseconds = std::chrono::duration<double, std::milli>;
  struct Slot {
    explicit Slot(size_t columns) : output(columns) {}
    ChannelizedBlock output;
    std::array<uint8_t, 8 * packets * 4> arrived;
    std::array<uint64_t, 8 * packets * 4 * 2> packet_time;
    uint64_t first_sample;
    Clock::time_point start, gpu_start, gpu_end;
  };
  struct WriterTiming {
    Clock::time_point first{}, last{}, last_output_start{};
    double max_block_ms = 0, max_channelize_ms = 0, max_output_ms = 0;
    double channelize_ms = 0, output_ms = 0, iq_ms = 0;
    size_t overlap_blocks = 0;
  } timing_stats;
  const size_t columns;
  // Finish GPU/filter initialization before pinning the output mappings.
  VoltageChannelizer channelizer;
  std::array<Slot, 2> slots;
  std::mutex mutex;
  std::condition_variable changed;
  // Keep every accepted input in order until commit. The first 'staged'
  // entries have completed GPU transfers, including any being written.
  std::deque<Config::PacketFinalDataType *> pending;
  size_t staged = 0, peak = 0;
  bool stopping = false, overflow = false;
  std::thread producer, writer;

  void finish_writer() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stopping = true;
    }
    changed.notify_all();
    if (producer.joinable())
      producer.join();
    if (writer.joinable())
      writer.join();
    // On a stage error neither thread may reuse an in-flight buffer.
    for (auto *data : pending)
      state_->release_buffer(data->buffer_index);
    pending.clear();
  }

  void run_stage(void (VoltageRecorder::*loop)()) {
    try {
      (this->*loop)();
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex);
      if (!error)
        error = std::current_exception();
      stopping = true;
      running = false;
      state_->running = false;
      changed.notify_all();
    }
  }

  void channelize_loop() {
    for (;;) {
      std::unique_lock<std::mutex> lock(mutex);
      changed.wait(lock, [&] {
        return error || (stopping && staged == pending.size()) ||
               (staged < slots.size() && staged < pending.size());
      });
      if (error || staged == pending.size())
        return;
      auto *data = pending[staged];
      auto &slot = slots[(blocks + staged) % slots.size()];
      lock.unlock();
      prepare(*data, slot);
      lock.lock();
      ++staged;
      changed.notify_all();
    }
  }

  void write_loop() {
    for (;;) {
      std::unique_lock<std::mutex> lock(mutex);
      changed.wait(lock, [&] {
        return error || staged || (stopping && pending.empty());
      });
      if (error || pending.empty())
        return;
      const auto &slot = slots[blocks % slots.size()];
      lock.unlock();
      const auto start = Clock::now();
      const double iq_ms = append(slot);
      const auto end = Clock::now();
      lock.lock();
      record_timing(slot, start, end, iq_ms);
      ++blocks;
      --staged;
      state_->release_buffer(pending.front()->buffer_index);
      pending.pop_front();
      changed.notify_all();
    }
  }

  static void extend(HighFive::DataSet &dataset, size_t n) {
    auto dims = dataset.getDimensions();
    dims[0] = n;
    dataset.resize(dims);
  }

  void prepare(const Config::PacketFinalDataType &data, Slot &slot) {
    static_assert(sizeof(Config::Sample) == 2);
    slot.start = Clock::now();
    slot.first_sample = data.start_seq_id;
    for (size_t ch = 0; ch < 8; ++ch) {
      for (size_t p = 0; p < packets; ++p) {
        for (size_t f = 0; f < 4; ++f) {
          const size_t index = (ch * packets + p) * 4 + f;
          const bool arrived = (*data.arrivals)[ch][p + 1][f];
          slot.arrived[index] = arrived;
          auto *stamp = &slot.packet_time[index * 2];
          stamp[0] = arrived ? data.timing[ch][p + 1][f][0] : UINT64_MAX;
          stamp[1] = arrived ? data.timing[ch][p + 1][f][1] : UINT64_MAX;
          auto &last = previous[ch][f];
          auto &run = consecutive[ch][f];
          if (!arrived || stamp[0] != last[0] + 64 ||
              ((stamp[1] != UINT64_MAX || last[1] != UINT64_MAX) &&
               (last[1] == UINT64_MAX ||
                stamp[1] != last[1] + 64 * sample_interval_ns)))
            run = 0;
          for (size_t half = 0; half < 2; ++half) {
            if (arrived && run < Filter::NR_TAPS)
              ++run;
            slot.output.valid[(ch * ticks + p * 2 + half) * 4 + f] =
                run == Filter::NR_TAPS;
          }
          last = {stamp[0], stamp[1]};
        }
      }
    }
    slot.gpu_start = Clock::now();
    channelizer.process(data, slot.output);
    slot.gpu_end = Clock::now();
  }

  double append(const Slot &slot) {
    const auto elapsed = raw ? raw->append(slot) : append_hdf5(slot);
    committed.write(uint64_t(blocks + 1));
    return elapsed;
  }

  double append_hdf5(const Slot &slot) {
    extend(iq, blocks + 1);
    extend(scales, blocks + 1);
    extend(arrivals, blocks + 1);
    extend(timing, blocks + 1);
    extend(fine_valid, blocks + 1);
    timing.select({blocks, 0, 0, 0, 0}, {1, 8, packets, 4, 2})
        .write_raw(slot.packet_time.data());
    arrivals.select({blocks, 0, 0, 0}, {1, 8, packets, 4})
        .write_raw(slot.arrived.data());
    const auto iq_start = Clock::now();
    iq.select({blocks, 0, 0, 0, 0, 0}, {1, 8, ticks, columns, bins, 2})
        .write_raw(reinterpret_cast<const int8_t *>(slot.output.iq.data()));
    const auto iq_end = Clock::now();
    scales.select({blocks, 0, 0, 0}, {1, 8, ticks / scale_ticks, columns})
        .write_raw(slot.output.scales.data());
    fine_valid.select({blocks, 0, 0, 0}, {1, 8, ticks, 4})
        .write_raw(slot.output.valid.data());
    extend(seq, blocks + 1);
    seq.select({blocks}, {1}).write_raw(&slot.first_sample);
    return Milliseconds(iq_end - iq_start).count();
  }

  void record_timing(const Slot &slot, Clock::time_point output_start,
                     Clock::time_point end, double iq_ms) {
    if (!blocks)
      timing_stats.first = slot.start;
    else if (slot.gpu_start < timing_stats.last &&
             slot.gpu_end > timing_stats.last_output_start)
      ++timing_stats.overlap_blocks;
    timing_stats.last_output_start = output_start;
    timing_stats.last = end;
    const double gpu_ms = Milliseconds(slot.gpu_end - slot.gpu_start).count();
    const double output_ms = Milliseconds(end - output_start).count();
    timing_stats.channelize_ms += gpu_ms;
    timing_stats.output_ms += output_ms;
    timing_stats.iq_ms += iq_ms;
    timing_stats.max_block_ms = std::max(
        timing_stats.max_block_ms, Milliseconds(end - slot.start).count());
    timing_stats.max_channelize_ms =
        std::max(timing_stats.max_channelize_ms, gpu_ms);
    timing_stats.max_output_ms =
        std::max(timing_stats.max_output_ms, output_ms);
  }

  std::array<uint64_t, 2> previous[8][4]{};
  unsigned consecutive[8][4]{};
  HighFive::DataSet iq, scales, fine_valid, arrivals, timing, seq;
  HighFive::Attribute committed;
  std::unique_ptr<voltage_recording::RawOutput> raw;
  size_t blocks = 0;
  std::exception_ptr error;
};
} // namespace

int main(int argc, char **argv) {
  try {
    argparse::ArgumentParser program("record_voltages_4_8");
    program.add_argument("--direct-raw")
        .help("Write direct raw voltage blocks beside the -v HDF5 metadata")
        .flag();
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
    const bool direct_raw = program.is_used("--direct-raw");
    HighFive::File file(
        args.output_filename, HighFive::File::Excl,
        direct_raw ? HighFive::FileAccessProps::Empty()
                   : spatial::stream_file_access(args.output_filename));
    write_hdf5_run_audit(file, args, argc, argv, 10, 2);
    if (!anchor.is_null())
      file.createAttribute<std::string>("utc_anchor_json", anchor.dump());
    auto finished = file.createAttribute<int>("finished", 0);
    file.createAttribute<uint64_t>("writer_capacity", writer_capacity);
    file.createAttribute<int>("first_coarse_channel", args.min_freq_channel);
    file.createAttribute<std::string>(
        "format",
        std::string(direct_raw ? "lambda-fine-raw-v1" : "lambda-fine-iq-v1"));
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
    VoltageRecorder recorder(file, streams,
                             direct_raw ? args.output_filename : "");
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
    recorder.sync_output();
    recorder.check();
    finished.write(1);
    file.flush();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Voltage recording failed: " << error.what() << '\n';
    return 1;
  }
}
