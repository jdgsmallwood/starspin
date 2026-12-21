// Included after the recorder's Config definition.
using Filter = FineChannelizer<Config, 40, float2>;
constexpr size_t ticks = Config::NR_TIME_STEPS_PER_FINE_CHANNEL;
constexpr size_t samples = Config::NR_TIME_STEPS_FOR_CORRELATION;
constexpr size_t history = (Filter::NR_TAPS - 1) * 32;
constexpr size_t bins = Config::NR_EFFECTIVE_FINE_CHANNELS;
using voltage_recording::scale_ticks;
static_assert(bins == voltage_recording::bins);

__global__ void prepare_filter(const char2 *raw, const int16_t *scale,
                               Filter::FilterInputType *input) {
  const unsigned time = blockIdx.x * blockDim.x + threadIdx.x;
  if (time >= samples)
    return;
  const unsigned s = blockIdx.y, ch = blockIdx.z, p = 1 + time / 64;
  // Device layout of complex<int8_t> is interleaved signed I/Q.
  const size_t packet = ch * (packets + 2) + p;
  const auto v = raw[((packet * 4 + s / 20) * 64 + time % 64) * 20 + s % 20];
  const int gain = scale[packet * 80 + s];
  (*input)[ch][s / 2][s % 2][history + time] =
      make_float2(v.x * gain, v.y * gain);
}

constexpr size_t iq_count(size_t columns) { return 8 * ticks * columns * bins; }
constexpr size_t scale_count(size_t columns) {
  return 8 * (ticks / scale_ticks) * columns;
}

// Each block owns its transfer destinations until the disk writer is done.
struct ChannelizedBlock {
  explicit ChannelizedBlock(size_t columns)
      : iq(iq_count(columns)), scales(scale_count(columns)) {}

  cuda_util::TransferBuffer<char2> iq;
  cuda_util::TransferBuffer<float> scales;
  std::array<uint8_t, 8 * ticks * 4> valid;
};

class VoltageChannelizer {
public:
  explicit VoltageChannelizer(const std::vector<int> &streams)
      : columns(streams.size()), filter(0),
        d_iq(make_device_ptr<char2>(iq_count(columns) * sizeof(char2))),
        d_scales(make_device_ptr<float>(scale_count(columns) * sizeof(float))),
        d_streams(make_device_ptr<int>(columns * sizeof(int))) {
    CUDA_CHECK(cudaMemset(input.get(), 0, sizeof(Filter::FilterInputType)));
    CUDA_CHECK(cudaMemcpy(d_streams.get(), streams.data(),
                          columns * sizeof(int), cudaMemcpyHostToDevice));
  }

  void process(const Config::PacketFinalDataType &data,
               ChannelizedBlock &block) {
    CUDA_CHECK(cudaMemcpy(raw.get(), data.samples, sizeof(*data.samples),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(scale.get(), data.scales, sizeof(*data.scales),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_valid.get(), block.valid.data(), block.valid.size(),
                          cudaMemcpyHostToDevice));
    prepare_filter<<<dim3((samples + 127) / 128, 80, 8), 128>>>(
        reinterpret_cast<const char2 *>(raw.get()),
        reinterpret_cast<const int16_t *>(scale.get()), input.get());
    CUDA_CHECK(cudaGetLastError());
    filter.launchAsync(nullptr, input.get(), output.get());
    voltage_recording::pack_fine<Filter>
        <<<dim3(columns, ticks / scale_ticks, 8), 32>>>(
            output.get(), d_valid.get(), d_streams.get(), d_iq.get(),
            d_scales.get());
    CUDA_CHECK(cudaGetLastError());
    // Close the FIR window across assembly blocks. Use a separate copy to
    // avoid overlapping cudaMemcpy2D source and destination allocations.
    auto *series = reinterpret_cast<float2 *>(input.get());
    const size_t pitch = (samples + history) * sizeof(float2);
    CUDA_CHECK(cudaMemcpy2D(tail.get(), history * sizeof(float2),
                            series + samples, pitch, history * sizeof(float2),
                            8 * 80, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(series, pitch, tail.get(), history * sizeof(float2),
                            history * sizeof(float2), 8 * 80,
                            cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(block.iq.data(), d_iq.get(),
                          block.iq.size() * sizeof(char2),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(block.scales.data(), d_scales.get(),
                          block.scales.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
  }

private:
  size_t columns;
  Filter filter;
  DevicePtr<Config::InputPacketSamplesType> raw =
      make_device_ptr<Config::InputPacketSamplesType>();
  DevicePtr<Config::PacketScalesType> scale =
      make_device_ptr<Config::PacketScalesType>();
  DevicePtr<Filter::FilterInputType> input =
      make_device_ptr<Filter::FilterInputType>();
  DevicePtr<Filter::FilterOutputType> output =
      make_device_ptr<Filter::FilterOutputType>();
  DevicePtr<float2> tail =
      make_device_ptr<float2>(8 * 80 * history * sizeof(float2));
  DevicePtr<uint8_t> d_valid = make_device_ptr<uint8_t>(8 * ticks * 4);
  DevicePtr<char2> d_iq;
  DevicePtr<float> d_scales;
  DevicePtr<int> d_streams;
};
