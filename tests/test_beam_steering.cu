#include "spatial/beam_steering.hpp"
#include "support/test_configs.hpp"
#include <gtest/gtest.h>

namespace {
using Coarse = test_support::SmallSingleFPGAConfig;
using Fine = test_support::SmallFineChannelizedConfig;

// Real gain loading, with deliberately different hardware and canonical order.
template <typename Config>
void check_steering_selection(bool canonical, bool tracked,
                              bool gains_enabled) {
  CommonArgs args;
  args.fpga_id_vec = {0};
  args.antenna_mapping = {{0, 40}, {1, 10}, {2, 30}, {3, 20}};
  args.canonical_antenna_mapping = {{0, 10}, {1, 20}, {2, 30}, {3, 40}};
  if (canonical)
    args.canonical_recv_perm = {1, 3, 2, 0};
  args.apply_gains = gains_enabled;
  if (tracked)
    args.beam_targets = {{"zenith", 0, 0}};
  args.steering_utc = "2026-10-29T02:00:00Z";
  args.frequency_plan = {100e6, 781250};
  const auto mapping =
      canonical ? args.canonical_antenna_mapping : args.antenna_mapping;
  if (tracked && gains_enabled) {
    if constexpr (Config::NR_FINE_CHANNELS > 1)
      args.gains["channel_axis"] = "fine_processing_index";
    for (size_t c = 0; c < Config::NR_CHANNELS; ++c)
      for (const auto &[receiver, antenna] : mapping)
        for (const auto *pol : {"XX", "YY"})
          args.gains["weights"][std::to_string(c)][pol]
                    [std::to_string(antenna)] = {
              {"real", float(antenna / 10) * (c % 2 + 1)}, {"imag", 0.0f}};
  }
  // The factory's gain array and the argument data must not be borrowed.
  auto steering = make_beam_steering<Config>(args, 1, mapping);
  args.gains = nullptr;
  auto moved = std::move(steering);
  EXPECT_EQ(moved.active(), tracked);
  auto device = make_device_ptr<BeamWeightsT<Config>>();
  CUDA_CHECK(cudaMemset(device.get(), 0, sizeof(BeamWeightsT<Config>)));
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  moved.register_buffer(device.get(), stream);
  EXPECT_EQ(moved.maybe_refresh(), tracked);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  BeamWeightsT<Config> actual{};
  CUDA_CHECK(
      cudaMemcpy(&actual, device.get(), sizeof(actual), cudaMemcpyDefault));
  for (size_t c = 0; c < Config::NR_CHANNELS; ++c)
    for (size_t p = 0; p < Config::NR_POLARIZATIONS; ++p)
      for (size_t r = 0; r < Config::NR_RECEIVERS; ++r) {
        float expected = tracked ? 1.0f / Config::NR_RECEIVERS : 0.0f;
        if (tracked && gains_enabled)
          expected /= float(mapping.at(r) / 10) * (c % 2 + 1);
        EXPECT_NEAR(__half2float(actual.weights[c][p][0][r].real()), expected,
                    0.0002f);
        EXPECT_EQ(__half2float(actual.weights[c][p][0][r].imag()), 0.0f);
      }
  CUDA_CHECK(cudaStreamDestroy(stream));
}
} // namespace

TEST(SteeringSetup, SelectsGainGridOrderAndApplicationOnce) {
  for (bool canonical : {false, true})
    for (bool tracked : {false, true})
      for (bool gains : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << "canonical=" << canonical << " tracked=" << tracked
                     << " gains=" << gains);
        check_steering_selection<Coarse>(canonical, tracked, gains);
        check_steering_selection<Fine>(canonical, tracked, gains);
      }
}

TEST(SteeringSetup, PulsarRetainsFineSchemaValidationForSingleBin) {
  CommonArgs args;
  args.apply_gains = true;
  args.beam_targets = {{"zenith", 0, 0}};
  args.gains["weights"] = json::object();
  EXPECT_THROW(make_beam_steering<Coarse>(args, 3, {},
                                          SteeringGainFormat::FineProcessing),
               std::runtime_error);
  args.apply_gains = false;
  EXPECT_NO_THROW(make_beam_steering<Coarse>(
      args, 3, {}, SteeringGainFormat::FineProcessing));
}

TEST(SteeringSetup, OwnsCalibrationSnapshotAcrossCallerChangesAndMoves) {
  Coarse::FineAntennaGains gains{};
  for (auto &channel : gains)
    for (auto &pol : channel)
      for (auto &gain : pol)
        gain = {2.0f, 0.0f};
  BeamSteering<Coarse> steering({{"zenith", 0, 0}}, {}, {{0, 0}},
                                {100e6, 781250}, 0, {}, 1.0, 1, &gains);
  gains = {}; // The caller may change or destroy its array after construction.
  auto moved = std::move(steering);
  auto device = make_device_ptr<BeamWeightsT<Coarse>>();
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  moved.register_buffer(device.get(), stream);
  ASSERT_TRUE(moved.maybe_refresh());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  BeamWeightsT<Coarse> actual{};
  CUDA_CHECK(
      cudaMemcpy(&actual, device.get(), sizeof(actual), cudaMemcpyDefault));
  EXPECT_EQ(__half2float(actual.weights[0][0][0][0].real()), 0.5f);
  CUDA_CHECK(cudaStreamDestroy(stream));
}
