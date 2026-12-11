// Tests LambdaProjectionPipeline (correlate, eigendecompose, and accumulate
// projection matrices) in fine-channelized, non-channelized, and unpadded
// receiver configurations.
#include "spatial/output.hpp"
#include "spatial/packet_formats.hpp"
#include "spatial/pipeline.hpp"
#include "spatial/pipeline_base.hpp"
#include "spatial/spatial.hpp"

#include "support/assertions.hpp"
#include "support/pipeline_harness.hpp"
#include "support/synthetic_packets.hpp"
#include "support/test_configs.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cuda_fp16.h>
#include <gtest/gtest.h>
#include <memory>

namespace {

using Config = test_support::SmallFineChannelizedProjectionConfig;

static_assert(Config::NR_FPGA_CHANNELS == 1, "test assumes 1 coarse channel");
static_assert(Config::NR_FINE_CHANNELS == 8, "test assumes 8 fine channels");
static_assert(Config::NR_FINE_CHANNEL_EDGE_TRIM == 1,
              "test assumes a 1-per-side edge trim");
static_assert(Config::NR_CHANNELS == 6,
              "widened channel count should be coarse * (fine - 2*edge_trim)");

constexpr int kSignalEigenvectors = 1;
constexpr int kRunsToAverage =
    1; // dump after every run, so the test sees output immediately

class FineChannelizedProjectionTest : public ::testing::Test {
protected:
  void TearDown() override {
    cudaDeviceSynchronize();
    cudaDeviceReset();
  }
};

std::complex<int8_t> constant_sample(size_t /*channel*/, size_t /*fpga*/,
                                     int /*packet*/, int /*time*/, int receiver,
                                     int polarization) {
  return std::complex<int8_t>((receiver + 1) * (polarization + 1), 0);
}

int16_t constant_scale(size_t /*channel*/, size_t /*fpga*/, int /*packet*/,
                       int /*receiver*/, int /*polarization*/) {
  return 1;
}

template <typename ConfigT> void run_and_check_rank_one_projection() {
  auto output = std::make_shared<SingleHostMemoryOutput<ConfigT>>();
  auto pipeline = test_support::pipeline_factories::make_projection_pipeline<
      ConfigT, kSignalEigenvectors, kRunsToAverage>(
      ConfigT::NR_PACKETS_FOR_CORRELATION);
  test_support::SyntheticPipelineRun<ConfigT> driver(*pipeline, output);

  driver.run(constant_sample, constant_scale);
  cudaDeviceSynchronize();

  test_support::assert_all_finite(*output->eigenvalues, "eigenvalues");
  test_support::assert_all_finite(*output->eigenvectors, "eigenvectors");

  const auto &values = *output->eigenvalues;
  const auto &vectors = *output->eigenvectors;
  constexpr size_t n = ConfigT::NR_RECEIVERS;
  double norm2 = 0;
  for (size_t i = 0; i < n; ++i)
    norm2 += (i + 1) * (i + 1);
  for (size_t c = 0; c < ConfigT::NR_CHANNELS; ++c)
    for (size_t p = 0; p < ConfigT::NR_POLARIZATIONS; ++p)
      for (size_t q = 0; q < ConfigT::NR_POLARIZATIONS; ++q) {
        for (size_t k = 0; k < n; ++k) {
          EXPECT_NEAR(values[c][p][q][k], k == n - 1 ? 1.0f : 0.0f, 2e-4f);
          for (size_t l = 0; l < n; ++l) {
            std::complex<float> inner = 0;
            for (size_t i = 0; i < n; ++i)
              inner +=
                  std::conj(vectors[c][p][q][k][i]) * vectors[c][p][q][l][i];
            EXPECT_NEAR(
                std::abs(inner - std::complex<float>(k == l ? 1 : 0, 0)), 0,
                2e-4f);
          }
        }
        // DC is FFT-shifted and edge-trimmed in the channelized path.
        constexpr size_t signal_channel =
            ConfigT::NR_FINE_CHANNELS > 1
                ? ConfigT::NR_FINE_CHANNELS / 2 -
                      ConfigT::NR_FINE_CHANNEL_EDGE_TRIM
                : 0;
        if (c != signal_channel)
          continue;
        for (size_t i = 0; i < n; ++i)
          for (size_t j = 0; j < n; ++j) {
            std::complex<float> projection = 0;
            for (size_t k = 0; k < n; ++k)
              projection += values[c][p][q][k] * vectors[c][p][q][k][i] *
                            std::conj(vectors[c][p][q][k][j]);
            EXPECT_NEAR(projection.real(), (i + 1) * (j + 1) / norm2, 2e-4);
            EXPECT_NEAR(projection.imag(), 0, 2e-4);
          }
      }
}

} // namespace

TEST_F(FineChannelizedProjectionTest, MatchesRankOneProjection) {
  run_and_check_rank_one_projection<Config>();
}

// Verify the non-channelized correlate+eigendecompose path.
TEST_F(FineChannelizedProjectionTest, DisabledConfigMatchesRankOneProjection) {
  using UnchannelizedConfig = test_support::SmallProjectionConfig;
  static_assert(UnchannelizedConfig::NR_FINE_CHANNELS == 1);
  run_and_check_rank_one_projection<UnchannelizedConfig>();
}

TEST_F(FineChannelizedProjectionTest,
       DisabledConfigWithUnpaddedReceiversMatchesRankOneProjection) {
  using UnpaddedConfig =
      LambdaConfig<1, 1, 8, 32, 2, 32, 4, 1, 32, 32, 1, false, 128, 1, 0>;
  static_assert(UnpaddedConfig::NR_RECEIVERS ==
                UnpaddedConfig::NR_PADDED_RECEIVERS);
  static_assert(UnpaddedConfig::NR_FINE_CHANNELS == 1);
  run_and_check_rank_one_projection<UnpaddedConfig>();
}
