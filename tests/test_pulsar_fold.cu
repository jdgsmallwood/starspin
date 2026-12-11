// End-to-end beamformer tests for LambdaPulsarFoldPipeline.
//
// Drives LambdaPulsarFoldPipeline through the PacketInput -> ProcessorState ->
// pipeline harness with PSRDADA output disabled (dada_key == 0) and verifies
// small half-precision weights, unity weights, zero weights, and BeamSteering
// updates both with and without RFI mitigation.
#include "spatial/output.hpp"
#include "spatial/packet_formats.hpp"
#include "spatial/pipeline.hpp"
#include "spatial/pipeline_base.hpp"
#include "spatial/spatial.hpp"

#include "support/pipeline_harness.hpp"
#include "support/synthetic_packets.hpp"
#include "support/test_configs.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cuda_fp16.h>
#include <gtest/gtest.h>
#include <memory>
#include <vector>

namespace {

using Config = test_support::SmallSingleFPGAConfig;
using Pipeline = LambdaPulsarFoldPipeline<Config, false>;

class PulsarFoldPipelineTest : public ::testing::Test {
protected:
  void SetUp() override {
    // Force CUDA runtime+driver initialization before constructing the
    // pipeline. LambdaPulsarFoldPipeline's first init-list member is
    // `correlator(cu::Device(0), ...)`, a *driver-API* call (cudawrappers)
    // that throws CUDA_ERROR_NOT_INITIALIZED ("initialization error") if the
    // CUDA context hasn't been created yet. In production the context already
    // exists because ProcessorState/Output allocate device memory before the
    // pipeline is built; here the pipeline (with a null Output) is the first
    // CUDA activity, so we initialize explicitly. cudaFree(0) is the idiomatic
    // way to trigger lazy CUDA init.
    cudaFree(0);
  }

  void TearDown() override {
    cudaDeviceSynchronize();
    cudaDeviceReset();
  }
};

// Constant non-zero (2, -2) sample / scale-1 input across every index -- the
// same proven non-zero stimulus PipelineHarnessSelfTest feeds.
std::complex<int8_t> constant_sample(int /*time*/, int /*receiver*/,
                                     int /*polarization*/) {
  return std::complex<int8_t>(2, -2);
}
int16_t unit_scale(int /*receiver*/, int /*polarization*/) { return 1; }

// Small (~1e-3) complex beam weights varying across receivers and
// polarizations to verify half-precision weights still produce non-zero beams.
BeamWeightsT<Config> make_small_beam_weights() {
  BeamWeightsT<Config> weights{};
  for (size_t c = 0; c < Config::NR_CHANNELS; ++c)
    for (size_t p = 0; p < Config::NR_POLARIZATIONS; ++p)
      for (size_t b = 0; b < Config::NR_BEAMS; ++b)
        for (size_t r = 0; r < Config::NR_RECEIVERS; ++r) {
          // ~1e-3 magnitude, sign/phase varied across receivers and pols.
          const float re = (1.0f + 0.3f * r + 0.5f * p) * 1.0e-3f *
                           ((r % 2 == 0) ? 1.0f : -1.0f);
          const float im = (2.0f - 0.2f * r + 0.4f * p) * 1.0e-3f *
                           ((p == 0) ? 1.0f : -1.0f);
          weights.weights[c][p][b][r] =
              std::complex<__half>(__float2half(re), __float2half(im));
        }
  return weights;
}

// Beam weights that are exactly zero -- the control that proves the non-zero
// assertions below are meaningful (this run must come out all zeros).
BeamWeightsT<Config> make_zero_beam_weights() { return BeamWeightsT<Config>{}; }

// Runs one synthetic correlation buffer through a real pulsar-fold pipeline and
// returns the device beam_output copied to host. `output = nullptr` keeps
// output_ null so the (already PSRDADA-guarded) streaming block is skipped; the
// beams are read straight from the device buffer instead.
std::vector<float> run_and_capture_beams(BeamWeightsT<Config> &weights) {
  auto pipeline =
      test_support::pipeline_factories::make_pulsar_fold_pipeline<Config>(
          &weights);
  test_support::SyntheticPipelineRun<Config> driver(*pipeline,
                                                    /*output=*/nullptr);
  driver.run_uniform(constant_sample, unit_scale);

  std::vector<float> beams(Pipeline::beam_output_size_bytes() / sizeof(float));
  pipeline->copy_latest_beam_output_to_host(beams.data());
  // The reclaimer uses the driver's ProcessorState. Join it before that state
  // goes out of scope; GPU synchronization alone does not stop its CPU thread.
  pipeline.reset();
  return beams;
}

bool any_nonzero(const std::vector<float> &v) {
  for (float x : v)
    if (x != 0.0f)
      return true;
  return false;
}

bool all_finite(const std::vector<float> &v) {
  for (float x : v)
    if (!std::isfinite(x))
      return false;
  return true;
}

} // namespace

// Small (~1e-3) non-zero weights must produce finite, non-zero beams.
TEST_F(PulsarFoldPipelineTest, SmallWeightsProduceNonZeroBeams) {
  auto weights = make_small_beam_weights();
  std::vector<float> beams = run_and_capture_beams(weights);

  EXPECT_TRUE(all_finite(beams)) << "beam_output contains NaN/Inf";
  EXPECT_TRUE(any_nonzero(beams))
      << "beam_output is entirely zero despite non-zero ~1e-3 weights and "
         "non-zero samples -- the beams did not make it through the pipeline";
}

// Unity weights are a second, simpler non-zero case (no possibility of any
// small-weight effect), to localize a failure: if this passes but the small
// weights fail, the problem is weight-magnitude related; if both fail, it's
// upstream of the weights (ingest/scale/permute).
TEST_F(PulsarFoldPipelineTest, UnityWeightsProduceNonZeroBeams) {
  auto weights = test_support::make_unity_beam_weights<Config>();
  std::vector<float> beams = run_and_capture_beams(weights);

  EXPECT_TRUE(all_finite(beams)) << "beam_output contains NaN/Inf";
  EXPECT_TRUE(any_nonzero(beams)) << "beam_output is entirely zero";
}

// Control: zero weights must give zero beams. Proves the non-zero assertions
// above aren't trivially satisfied by leftover/uninitialized device memory.
TEST_F(PulsarFoldPipelineTest, ZeroWeightsProduceZeroBeams) {
  auto weights = make_zero_beam_weights();
  std::vector<float> beams = run_and_capture_beams(weights);

  EXPECT_TRUE(all_finite(beams)) << "beam_output contains NaN/Inf";
  EXPECT_FALSE(any_nonzero(beams))
      << "beam_output is non-zero with zero weights -- the beam buffer is not "
         "actually being written by this run (stale memory?)";
}

// With RFI_MITIGATE=false, BeamSteering refreshes must re-permute b.weights
// into weights_permuted before the beamforming GEMM. Starting from zero
// initial weights makes a zenith steering refresh immediately observable.
TEST_F(PulsarFoldPipelineTest, TrackingWeightsAreAppliedWithoutRFIMitigate) {
  BeamWeightsT<Config> zero_weights{};

  // A zenith target is direction-independent (no casacore call needed) and
  // produces non-zero steering weights: 1/NR_RECEIVERS for every
  // receiver/channel/pol. These are written into b.weights by the first
  // maybe_refresh() (which fires during the constructor's warmup run because
  // last_update_ is epoch-initialised and thus always overdue on the first
  // call).
  BeamTarget zenith;
  zenith.mode = "zenith";

  auto pipeline =
      test_support::pipeline_factories::make_tracked_pulsar_fold_pipeline<
          Config>(&zero_weights, {zenith});
  test_support::SyntheticPipelineRun<Config> driver(*pipeline,
                                                    /*output=*/nullptr);
  driver.run_uniform(constant_sample, unit_scale);

  std::vector<float> beams(Pipeline::beam_output_size_bytes() / sizeof(float));
  pipeline->copy_latest_beam_output_to_host(beams.data());
  pipeline.reset(); // join the reclaimer before destroying its ProcessorState

  EXPECT_TRUE(all_finite(beams)) << "beam_output contains NaN/Inf";
  EXPECT_TRUE(any_nonzero(beams))
      << "beam_output is zero despite active zenith BeamSteering refresh";
}

TEST_F(PulsarFoldPipelineTest,
       TrackingWeightsRefreshUnmitigatedBeamWithRFIMitigate) {
  BeamWeightsT<Config> zero_weights{};
  BeamTarget zenith;
  zenith.mode = "zenith";
  BeamSteering<Config> beam_steering({zenith}, {}, {}, FrequencyPlan{}, 0,
                                     ArrayLocation{}, 3600.0, 1);
  auto pipeline = std::make_unique<LambdaPulsarFoldPipeline<Config, true>>(
      &zero_weights, std::unordered_map<int, int>{{0, 1}}, 0, /*dada_key=*/0,
      "", /*rfi_dada_key=*/0, std::move(beam_steering));
  test_support::SyntheticPipelineRun<Config> driver(*pipeline,
                                                    /*output=*/nullptr);
  driver.run_uniform(constant_sample, unit_scale);

  // BeamOutput is [num_beams][time][channel][pol][complex]; the first half is
  // beam slot 0 (unmitigated), which must reflect the zenith steering refresh.
  std::vector<float> beams(
      LambdaPulsarFoldPipeline<Config, true>::beam_output_size_bytes() /
      sizeof(float));
  pipeline->copy_latest_beam_output_to_host(beams.data());
  pipeline.reset();

  const size_t slot0_elems = beams.size() / 2;
  bool slot0_nonzero = false;
  for (size_t i = 0; i < slot0_elems; ++i) {
    if (beams[i] != 0.0f) {
      slot0_nonzero = true;
      break;
    }
  }
  EXPECT_TRUE(all_finite(beams)) << "beam_output contains NaN/Inf";
  EXPECT_TRUE(slot0_nonzero)
      << "unmitigated beam slot 0 stayed zero despite zenith BeamSteering "
         "refresh under RFI_MITIGATE=true";
}
