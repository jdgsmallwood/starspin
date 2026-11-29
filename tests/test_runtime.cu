#include "spatial/observing_run.hpp"
#include "support/test_configs.hpp"
#include <gtest/gtest.h>
#include <type_traits>

static_assert(!std::is_copy_constructible_v<ManagedCufftPlan>);
static_assert(!std::is_move_constructible_v<ManagedCufftPlan>);

TEST(CudaGraphCapture, ReplaysRecordedWork) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  int *device;
  ASSERT_EQ(cudaMalloc(&device, sizeof(int)), cudaSuccess);
  cudaGraphExec_t graph = nullptr;
  ASSERT_TRUE(capture_cuda_graph(
      stream,
      [&] { CUDA_CHECK(cudaMemsetAsync(device, 0, sizeof(int), stream)); },
      graph));
  ASSERT_EQ(cudaMemset(device, 0xff, sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(graph, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  int value = -1;
  ASSERT_EQ(cudaMemcpy(&value, device, sizeof(value), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(value, 0);
  EXPECT_EQ(cudaGraphExecDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(CudaGraphCapture, FailedEnqueueAllowsEagerWorkAndAnotherCapture) {
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  int *device;
  ASSERT_EQ(cudaMalloc(&device, sizeof(int)), cudaSuccess);
  cudaGraphExec_t graph = nullptr;
  EXPECT_FALSE(capture_cuda_graph(
      stream,
      [&] {
        CUDA_CHECK(cudaMemsetAsync(device, 0xff, sizeof(int), stream));
        throw std::runtime_error("capture-incompatible operation");
      },
      graph));
  EXPECT_EQ(graph, nullptr);
  EXPECT_FALSE(capture_cuda_graph(
      stream,
      [&] {
        EXPECT_EQ(cudaStreamSynchronize(stream),
                  cudaErrorStreamCaptureUnsupported);
      },
      graph));
  EXPECT_EQ(graph, nullptr);
  ASSERT_EQ(cudaMemsetAsync(device, 0, sizeof(int), stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  int value = -1;
  ASSERT_EQ(cudaMemcpy(&value, device, sizeof(value), cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(value, 0);
  ASSERT_TRUE(capture_cuda_graph(
      stream,
      [&] { CUDA_CHECK(cudaMemsetAsync(device, 0, sizeof(int), stream)); },
      graph));
  EXPECT_EQ(cudaGraphExecDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

namespace {
struct RunChecks {
  int armed = 0;
  std::atomic<int> receiving{0}, exited{0};
  bool writers_started = false, writers_stopped = false;
  std::atomic<bool> gpu_flush_finished{false};
  int flushes = 0;
};

class TestCapture : public PacketInput {
public:
  TestCapture(RunChecks &checks, int expected_stride, bool fail = false)
      : checks_(checks), expected_stride_(expected_stride), fail_(fail) {}
  void arm_zero_copy(ProcessorStateBase &state) override {
    EXPECT_EQ(state.nr_capture_threads, expected_stride_);
    EXPECT_EQ(checks_.receiving.load(), 0);
    if (fail_)
      throw std::runtime_error("arming failed");
    ++checks_.armed;
  }
  void get_packets(ProcessorStateBase &state) override {
    EXPECT_TRUE(checks_.writers_started);
    ++checks_.receiving;
    while (state.running.load())
      std::this_thread::yield();
    ++checks_.exited;
  }

private:
  RunChecks &checks_;
  int expected_stride_;
  bool fail_;
};

class TestPipeline : public GPUPipeline {
public:
  explicit TestPipeline(RunChecks &checks) : checks_(checks) {}
  void execute_pipeline(FinalPacketData *, bool = false) override {}
  void dump_visibilities(uint64_t = 0) override {
    EXPECT_EQ(checks_.receiving.load(), checks_.exited.load());
    EXPECT_FALSE(checks_.writers_stopped);
    ++checks_.flushes;
    CUDA_CHECK(cudaLaunchHostFunc(
        nullptr,
        [](void *data) {
          static_cast<RunChecks *>(data)->gpu_flush_finished.store(true);
        },
        &checks_));
  }

private:
  RunChecks &checks_;
};

struct TestOutput {
  RunChecks &checks;
  bool running_ = true;
  void start_writer_loop() { checks.writers_started = true; }
  void stop_writers() {
    EXPECT_EQ(checks.flushes, 1);
    EXPECT_TRUE(checks.gpu_flush_finished.load());
    checks.writers_stopped = true;
  }
};

using Config = test_support::SmallSingleFPGAConfig;
using State = ProcessorState<Config, 3, 64>;
} // namespace

TEST(ObservingRun, LiveArmingPrecedesThreadsAndFinishIsIdempotent) {
  RunChecks checks;
  TestPipeline pipeline(checks);
  State state(Config::NR_PACKETS_FOR_CORRELATION,
              Config::NR_TIME_STEPS_PER_PACKET, 0, {}, {{0, 0}});
  state.set_pipeline(&pipeline);
  auto output = std::make_shared<TestOutput>(TestOutput{checks});
  std::vector<std::unique_ptr<PacketInput>> captures;
  for (int i = 0; i < 2; ++i)
    captures.push_back(std::make_unique<TestCapture>(checks, 2));
  CommonArgs args;
  {
    ObservingRun run(state, pipeline, output, captures, args);
    EXPECT_EQ(checks.armed, 2);
    run.start();
    run.finish();
    run.finish();
    EXPECT_EQ(checks.exited.load(), 2);
    EXPECT_TRUE(checks.writers_stopped);
  }
  EXPECT_EQ(checks.flushes, 1);
}

TEST(ObservingRun, ReplayRetainsSequentialModeAndScopeExitFinishes) {
  RunChecks checks;
  TestPipeline pipeline(checks);
  State state(Config::NR_PACKETS_FOR_CORRELATION,
              Config::NR_TIME_STEPS_PER_PACKET, 0, {}, {{0, 0}});
  state.set_pipeline(&pipeline);
  auto output = std::make_shared<TestOutput>(TestOutput{checks});
  std::vector<std::unique_ptr<PacketInput>> captures;
  captures.push_back(std::make_unique<TestCapture>(checks, 0));
  CommonArgs args;
  args.pcap_filename = "synthetic.pcap";
  {
    ObservingRun run(state, pipeline, output, captures, args);
    EXPECT_EQ(state.nr_capture_threads, 0);
    EXPECT_EQ(checks.armed, 0);
    run.start();
  }
  EXPECT_EQ(checks.exited.load(), 1);
  EXPECT_TRUE(checks.writers_stopped);
  EXPECT_EQ(checks.flushes, 1);
}

TEST(ObservingRun, ArmingFailureStartsNoThreadsOrWriters) {
  RunChecks checks;
  TestPipeline pipeline(checks);
  State state(Config::NR_PACKETS_FOR_CORRELATION,
              Config::NR_TIME_STEPS_PER_PACKET, 0, {}, {{0, 0}});
  auto output = std::make_shared<TestOutput>(TestOutput{checks});
  std::vector<std::unique_ptr<PacketInput>> captures;
  captures.push_back(std::make_unique<TestCapture>(checks, 1, true));
  CommonArgs args;
  EXPECT_THROW((ObservingRun(state, pipeline, output, captures, args)),
               std::runtime_error);
  EXPECT_FALSE(checks.writers_started);
  EXPECT_EQ(checks.receiving.load(), 0);
  EXPECT_EQ(checks.flushes, 0);
}

TEST(CutensorSetupTest, UnknownPermutationThrowsOutOfRange) {
  CutensorSetup setup({{'a', 4}}, CUTENSOR_R_16F);
  float alpha = 1.0f;
  EXPECT_THROW(setup.runPermutation("nonexistent", alpha,
                                    static_cast<const void *>(nullptr), nullptr,
                                    nullptr),
               std::out_of_range);
}

TEST(CommonArgsTest, CanonicalGainsNearZeroDefaultsToUnity) {
  CommonArgs args;
  args.min_freq_channel = 0;
  args.gains =
      nlohmann::json{{"weights",
                      {{"0",
                        {{"XX", {{"10", {{"real", 0.0}, {"imag", 0.0}}}}},
                         {"YY", {{"10", {{"real", 2.0}, {"imag", 0.0}}}}}}}}}};
  const std::unordered_map<int, int> canonical_map{{0, 10}};
  auto gains = get_gains_structure_canonical<Config>(args, canonical_map);
  EXPECT_FLOAT_EQ(gains[0][0][0].real(), 1.0f);
  EXPECT_FLOAT_EQ(gains[0][0][0].imag(), 0.0f);
  EXPECT_FLOAT_EQ(gains[0][1][0].real(), 0.5f);
  EXPECT_FLOAT_EQ(gains[0][1][0].imag(), 0.0f);
}
