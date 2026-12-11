#pragma once
#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

class ProcessorStateBase;
class Output;
struct FinalPacketData;

// Abstract GPU pipeline interface. Derived pipelines call
// state_->release_buffer(...) once input samples are transferred to the GPU.
class GPUPipeline {
public:
  virtual ~GPUPipeline() = default;

  void set_state(ProcessorStateBase *state) { state_ = state; }
  void set_output(std::shared_ptr<Output> output) { output_ = output; }
  virtual void set_subpacket_delays(int *delays_subpacket) {
    subpacket_delays_ = delays_subpacket;
  }
  virtual void set_antenna_gains(std::complex<float> *gains) { gains_ = gains; }
  virtual void set_fine_delays(const float * /*delays_ns*/,
                               double /*base_freq_hz*/,
                               double /*channel_bw_hz*/, int /*min_freq_ch*/) {}
  virtual void set_stream_permutation(const std::vector<int> & /*recv_perm*/,
                                      const std::vector<int> & /*pol_perm*/) {
    throw std::runtime_error(
        "set_stream_permutation not supported by this pipeline type");
  }
  virtual void execute_pipeline(FinalPacketData *packet_data,
                                const bool dummy_run = false) = 0;
  virtual void dump_visibilities(const uint64_t end_seq_num = 0) = 0;

protected:
  // Initialized to nullptr so constructor warmup runs skip release_buffer.
  ProcessorStateBase *state_ = nullptr;
  std::shared_ptr<Output> output_;
  int *subpacket_delays_ = nullptr;
  std::complex<float> *gains_ = nullptr;
};
