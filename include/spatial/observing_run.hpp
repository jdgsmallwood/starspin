#pragma once

#include "spatial/common.hpp"

// Own threads until input has stopped, GPU work has finished and writers drain.
template <typename State, typename WriterOutput> class ObservingRun {
public:
  ObservingRun(State &state, GPUPipeline &pipeline,
               std::shared_ptr<WriterOutput> output,
               std::vector<std::unique_ptr<PacketInput>> &captures,
               const CommonArgs &args)
      : state_(state), pipeline_(pipeline), output_(std::move(output)),
        captures_(captures) {
    // ibverbs reserves ring slots while arming; publish its stride first.
    state_.nr_capture_threads =
        args.pcap_filename.empty() ? static_cast<int>(captures_.size()) : 0;
    if (args.pcap_filename.empty()) {
#ifdef HAVE_IBVERBS
      arm_gpudirect_captures(captures_, state_);
#endif
      for (auto &capture : captures_)
        capture->arm_zero_copy(state_);
    }
  }

  ObservingRun(const ObservingRun &) = delete;
  ObservingRun &operator=(const ObservingRun &) = delete;

  ~ObservingRun() {
    try {
      finish();
    } catch (const std::exception &error) {
      std::cerr << "Observing run cleanup failed: " << error.what() << '\n';
    }
  }

  void start() {
    if (started_ || !state_.running.load())
      throw std::logic_error("Observing run already started or stopped");
    started_ = true;
    try {
      output_->start_writer_loop();
      processor_ = std::thread([this] { state_.process_packets(); });
      feeder_ = std::thread([this] { state_.pipeline_feeder(); });
      for (auto &capture : captures_) {
        auto *input = capture.get();
        receivers_.emplace_back([this, input] { input->get_packets(state_); });
      }
    } catch (...) {
      finish();
      throw;
    }
  }

  // Apps can stop input before joining their own diagnostic threads.
  void stop() {
    if (!started_)
      return;
    state_.shutdown();
    for (auto &receiver : receivers_)
      if (receiver.joinable())
        receiver.join();
    if (processor_.joinable())
      processor_.join();
    if (feeder_.joinable())
      feeder_.join();
  }

  void finish() {
    if (!started_)
      return;
    stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    pipeline_.dump_visibilities();
    CUDA_CHECK(cudaDeviceSynchronize());
    output_->running_ = false;
    output_->stop_writers();
    started_ = false;
  }

private:
  State &state_;
  GPUPipeline &pipeline_;
  std::shared_ptr<WriterOutput> output_;
  std::vector<std::unique_ptr<PacketInput>> &captures_;
  std::vector<std::thread> receivers_;
  std::thread processor_, feeder_;
  bool started_ = false;
};
