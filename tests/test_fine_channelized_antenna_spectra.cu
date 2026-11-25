// Exercises pre-correlation fine channelization wired into
// LambdaAntennaSpectraPipeline -- the pipeline that previously computed
// per-antenna spectra via a whole-band cuFFT after channelization landed for
// LambdaGPUPipeline (see test_fine_channelizer.cu); that whole-band
// FFT/detect/downsample triad is now deleted for NR_FINE_CHANNELS > 1 in favour
// of channelizer_output_to_antenna_power (spatial.cuh), since gpu-filter's fine
// channels are themselves the frequency decomposition.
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

using Config = test_support::SmallFineChannelizedAntennaSpectraConfig;

static_assert(Config::NR_FPGA_CHANNELS == 1, "test assumes 1 coarse channel");
static_assert(Config::NR_FINE_CHANNELS == 8, "test assumes 8 fine channels");
static_assert(Config::NR_FINE_CHANNEL_EDGE_TRIM == 1,
              "test assumes a 1-per-side edge trim");
static_assert(Config::NR_CHANNELS == 6,
              "widened channel count should be coarse * (fine - 2*edge_trim)");

// Minimal Output implementation that just lands
// MultiChannelAntennaFFTOutputType in host memory -- SingleHostMemoryOutput<T>
// can't be reused here since its FFTOutput is hardcoded to T::FFTOutputType
// (LambdaGPUPipeline/LambdaBeamformedSpectraPipeline's whole-band-FFT type),
// not T::MultiChannelAntennaFFTOutputType (this pipeline's per-antenna spectra
// type).
template <typename T> class AntennaFFTHostOutput : public Output {
public:
  typename T::MultiChannelAntennaFFTOutputType *fft_output;

  AntennaFFTHostOutput() {
    CUDA_CHECK(cudaMallocHost((void **)&fft_output, sizeof(*fft_output)));
  }
  ~AntennaFFTHostOutput() { CUDA_CHECK(cudaFreeHost(fft_output)); }

  size_t register_beam_data_block(size_t, size_t) override { return 1; }
  size_t register_visibilities_block(size_t, size_t, int, int) override {
    return 1;
  }
  size_t register_eigendecomposition_data_block(size_t, size_t) override {
    return 1;
  }
  size_t register_fft_block(size_t, size_t) override { return 1; }

  void *get_beam_data_landing_pointer(size_t) override { return nullptr; }
  void *get_visibilities_landing_pointer(size_t) override { return nullptr; }
  void *get_arrivals_data_landing_pointer(size_t) override { return nullptr; }
  void *get_eigenvalues_data_landing_pointer(size_t) override {
    return nullptr;
  }
  void *get_eigenvectors_data_landing_pointer(size_t) override {
    return nullptr;
  }
  void *get_nulled_eigenmode_counts_landing_pointer(size_t) override {
    return nullptr;
  }
  void *get_beam_counts_landing_pointer(size_t) override { return nullptr; }
  void *get_fft_landing_pointer(size_t) override { return (void *)fft_output; }

  void register_beam_data_transfer_complete(size_t) override {}
  void register_visibilities_transfer_complete(size_t) override {}
  void register_arrivals_transfer_complete(size_t) override {}
  void register_eigendecomposition_data_transfer_complete(size_t) override {}
  void register_beam_counts_transfer_complete(size_t) override {}
  void register_fft_transfer_complete(size_t) override {}
};

class FineChannelizedAntennaSpectraTest : public ::testing::Test {
protected:
  void TearDown() override {
    cudaDeviceSynchronize();
    cudaDeviceReset();
  }
};

std::complex<int8_t> tagged_tone_sample(size_t /*channel*/, size_t /*fpga*/,
                                        int /*packet*/, int time, int receiver,
                                        int polarization) {
  const int re[] = {4, 3, 0, -3, -4, -3, 0, 3};
  const int im[] = {0, 3, 4, 3, 0, -3, -4, -3};
  const int t = (receiver % 2 + 1) * time % 8;
  const int amplitude = receiver + 1;
  return {
      static_cast<int8_t>(amplitude * re[t]),
      static_cast<int8_t>(amplitude * im[t] * (polarization == 0 ? 1 : -1))};
}

int16_t unit_scale(size_t /*channel*/, size_t /*fpga*/, int /*packet*/,
                   int /*receiver*/, int /*polarization*/) {
  return 1;
}

// Check tone locations and receiver amplitudes through both frequency paths.
template <typename ConfigT> void run_and_check_tagged_tones() {
  auto output = std::make_shared<AntennaFFTHostOutput<ConfigT>>();
  auto pipeline =
      test_support::pipeline_factories::make_antenna_spectra_pipeline<ConfigT>(
          ConfigT::NR_PACKETS_FOR_CORRELATION);
  test_support::SyntheticPipelineRun<ConfigT> driver(*pipeline, output);

  driver.run(tagged_tone_sample, unit_scale);
  cudaDeviceSynchronize();

  using Element = std::remove_all_extents_t<
      typename ConfigT::MultiChannelAntennaFFTOutputType>;
  constexpr size_t n =
      sizeof(typename ConfigT::MultiChannelAntennaFFTOutputType) /
      sizeof(Element);
  const Element *flat = reinterpret_cast<const Element *>(output->fft_output);
  bool any_nonzero = false;
  for (size_t i = 0; i < n; ++i) {
    ASSERT_TRUE(std::isfinite(flat[i])) << "element " << i << " is not finite";
    ASSERT_GE(flat[i], 0.0f)
        << "element " << i << ": power must be non-negative";
    if (flat[i] > 0.0f)
      any_nonzero = true;
  }
  EXPECT_TRUE(any_nonzero) << "tagged tones should produce nonzero power";
  constexpr size_t lanes = ConfigT::NR_RECEIVERS;
  constexpr size_t bins =
      ConfigT::NR_TIME_STEPS_PER_FINE_CHANNEL / ConfigT::FFT_DOWNSAMPLE_FACTOR;
  for (size_t p = 0; p < ConfigT::NR_POLARIZATIONS; ++p)
    for (size_t lane = 0; lane < lanes; ++lane) {
      const int tone = (lane % 2 + 1) * (p == 0 ? 1 : -1);
      size_t peak = 0;
      double maximum = -1, total = 0;
      const size_t frequencies =
          ConfigT::NR_FINE_CHANNELS > 1 ? ConfigT::NR_CHANNELS : bins;
      for (size_t f = 0; f < frequencies; ++f) {
        double power = 0;
        if constexpr (ConfigT::NR_FINE_CHANNELS > 1) {
          for (size_t t = 0; t < bins; ++t)
            power += (*output->fft_output)[f][p][lane][t];
        } else {
          power = (*output->fft_output)[0][p][lane][f];
        }
        total += power;
        if (power > maximum) {
          maximum = power;
          peak = f;
        }
      }
      if (lane >= 2) {
        double reference_power = 0;
        for (size_t c = 0; c < ConfigT::NR_CHANNELS; ++c)
          for (size_t t = 0; t < bins; ++t)
            reference_power += (*output->fft_output)[c][p][lane - 2][t];
        const double amplitude_ratio = (lane + 1.0) / (lane - 1.0);
        ASSERT_GT(reference_power, 0);
        EXPECT_NEAR(total / reference_power, amplitude_ratio * amplitude_ratio,
                    0.04)
            << "receiver amplitude order at pol=" << p << " receiver=" << lane;
      }
      const size_t expected = ConfigT::NR_FINE_CHANNELS > 1
                                  ? tone + ConfigT::NR_FINE_CHANNELS / 2 -
                                        ConfigT::NR_FINE_CHANNEL_EDGE_TRIM
                                  : (tone > 0 ? tone * 16 : 128 + tone * 16) /
                                        ConfigT::FFT_DOWNSAMPLE_FACTOR;
      EXPECT_EQ(peak, expected) << "pol=" << p << " lane=" << lane;
      ASSERT_GT(total, 0);
      EXPECT_GT(maximum / total, 0.5) << "pol=" << p << " lane=" << lane;
    }
}

} // namespace

TEST_F(FineChannelizedAntennaSpectraTest, ResolvesTaggedTones) {
  run_and_check_tagged_tones<Config>();
}

// Regression guard: the original whole-band-FFT path (NR_FINE_CHANNELS == 1,
// the historical default before channelization existed) must keep working
// unmodified alongside the new channelizer wiring added in the same pipeline.
TEST_F(FineChannelizedAntennaSpectraTest, DisabledConfigResolvesTaggedTones) {
  using UnchannelizedConfig = test_support::SmallAntennaSpectraConfig;
  static_assert(UnchannelizedConfig::NR_FINE_CHANNELS == 1);
  run_and_check_tagged_tones<UnchannelizedConfig>();
}
