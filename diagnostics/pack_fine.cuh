#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace voltage_recording {
constexpr int bins = 27;
constexpr int scale_ticks = 16;

// One warp packs the 27 retained bins for one stream over 16 fine ticks.
// A common scale preserves relative amplitudes across those bins and ticks.
template <typename Filter>
__global__ void pack_fine(const typename Filter::FilterOutputType *fine,
                          const uint8_t *valid, const int *streams,
                          char2 *packed, float *scales) {
  constexpr size_t ticks = Filter::NR_SAMPLES_PER_FINE_CHANNEL;
  const int col = blockIdx.x, group = blockIdx.y, ch = blockIdx.z;
  const int bin = threadIdx.x, s = streams[col], nstreams = gridDim.x;
  float2 values[scale_ticks];
  float peak = 0;
  for (int t = 0; t < scale_ticks; ++t) {
    const int tick = group * scale_ticks + t;
    values[t] = make_float2(0, 0);
    if (bin < bins && valid[(ch * ticks + tick) * 4 + s / 20]) {
      constexpr int width = Filter::NR_TIMES_PER_OUTPUT_BLOCK;
      values[t] =
          (*fine)[ch][bin + 3][tick / width][s / 2][s % 2][tick % width];
      peak = fmaxf(peak, fmaxf(fabsf(values[t].x), fabsf(values[t].y)));
    }
  }
  for (int offset = 16; offset; offset /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
  const float scale = peak / 127.f;
  if (!bin)
    scales[(ch * (ticks / scale_ticks) + group) * nstreams + col] = scale;
  if (bin < bins) {
    for (int t = 0; t < scale_ticks; ++t) {
      const int tick = group * scale_ticks + t;
      const float2 v = values[t];
      packed[((ch * ticks + tick) * nstreams + col) * bins + bin] =
          scale > 0 ? make_char2(__float2int_rn(v.x / scale),
                                 __float2int_rn(v.y / scale))
                    : make_char2(0, 0);
    }
  }
}
} // namespace voltage_recording
