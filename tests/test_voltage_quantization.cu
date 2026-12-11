#include "../diagnostics/pack_fine.cuh"
#include <algorithm>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {
struct TestFilter {
  static constexpr int NR_SAMPLES_PER_FINE_CHANNEL = 32;
  static constexpr int NR_TIMES_PER_OUTPUT_BLOCK = 4;
  using FilterOutputType = float2[1][32][8][40][2][4];
};

// Managed memory keeps the hand-specified input and expected bytes visible on
// the host while exercising the same CUDA kernel launched by the recorder.
template <typename T> struct Managed {
  T *data = nullptr;
  explicit Managed(size_t count) {
    if (cudaMallocManaged(&data, count * sizeof(T)) != cudaSuccess)
      throw std::runtime_error("could not allocate quantization test data");
  }
  ~Managed() { cudaFree(data); }
};

TEST(VoltageQuantization, ExactBytesAndScales) {
  constexpr int ticks = 32, columns = 2, bins = 27;
  Managed<TestFilter::FilterOutputType> fine(1);
  Managed<uint8_t> valid(ticks * 4);
  Managed<int> streams(columns);
  Managed<char2> packed(ticks * columns * bins);
  Managed<float> scales(2 * columns);
  streams.data[0] = 61;
  streams.data[1] = 4;
  std::fill_n(valid.data, ticks * 4, 1);
  valid.data[7 * 4 + 3] = 0;
  // All of stream 4's second group is missing; stream 61's second group
  // contains genuine zeros. Both must write zero scales AND zero bytes.
  for (int t = 16; t < ticks; ++t)
    valid.data[t * 4] = 0;

  std::fill_n(reinterpret_cast<float2 *>(fine.data),
              sizeof(TestFilter::FilterOutputType) / sizeof(float2),
              make_float2(1e6f, -1e6f));
  std::fill_n(packed.data, ticks * columns * bins, make_char2(-128, -128));
  std::fill_n(scales.data, 4, -1.f);
  std::vector<char2> expected(ticks * columns * bins, make_char2(0, 0));
  for (int t = 0; t < ticks; ++t) {
    for (int c = 0; c < columns; ++c) {
      const int src = streams.data[c];
      for (int b = 0; b < bins; ++b) {
        if (!valid.data[t * 4 + src / 20])
          continue; // masked data and discarded edge bins retain huge values
        auto &v = (*fine.data)[0][b + 3][t / 4][src / 2][src % 2][t % 4];
        v = make_float2(0, 0);
        if (t >= 16)
          continue;
        // Exactly representable gains. The only peak is in the final tick
        // and bin. Its sign and component differ between streams.
        const float gain = c == 0 ? 2.f : 0.25f;
        auto &q = expected[(t * columns + c) * bins + b];
        if (t == 15 && b == 26) {
          v = c == 0 ? make_float2(0, -127 * gain) : make_float2(127 * gain, 0);
          q = c == 0 ? make_char2(0, -127) : make_char2(127, 0);
        } else if (b == 0) {
          v = make_float2(2.5f * gain, -3.5f * gain);
          q = make_char2(2, -4); // round ties to even on both signs
        } else if (b == 1) {
          v = make_float2(-0.5f * gain, 1.5f * gain);
          q = make_char2(0, 2);
        } else if (b == 2) {
          v = make_float2(126.75f * gain, -126.75f * gain);
          q = make_char2(127, -127);
        } else if (b == 3) {
          v = make_float2(0.499f * gain, -0.501f * gain);
          q = make_char2(0, -1);
        }
      }
    }
  }
  voltage_recording::pack_fine<TestFilter><<<dim3(columns, 2), 32>>>(
      fine.data, valid.data, streams.data, packed.data, scales.data);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  EXPECT_EQ(scales.data[0], 2.f);
  EXPECT_EQ(scales.data[1], 0.25f);
  EXPECT_EQ(scales.data[2], 0.f);
  EXPECT_EQ(scales.data[3], 0.f);
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(packed.data[i].x, expected[i].x) << "I at offset " << i;
    ASSERT_EQ(packed.data[i].y, expected[i].y) << "Q at offset " << i;
  }
}
} // namespace
