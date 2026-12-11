#include "spatial/output_transfer.hpp"
#include "spatial/writers.hpp"
#include <future>
#include <gtest/gtest.h>

namespace {
struct TransferConfig {
  using BeamOutputType = int;
  using ArrivalsOutputType = bool;
  using VisibilitiesOutputType = int;
  using FFTOutputType = int;
  using EigenvalueOutputType = int;
  using EigenvectorOutputType = int;
};

template <typename Base, typename Block> struct RecordingWriter : Base {
  RecordingWriter() : Base(2) {}
  void process_block(const Block &block) override { records.push_back(block); }
  void flush() override {}
  std::vector<Block> records;
};
using BeamRecorder =
    RecordingWriter<BeamWriter<int, bool, int>, BeamBlock<int, bool, int>>;
using VisRecorder = RecordingWriter<VisibilitiesWriter<int>, VisBlock<int>>;
using EigenRecorder =
    RecordingWriter<EigenWriter<int, int, int>, EigenBlock<int, int, int>>;
using FFTRecorder = RecordingWriter<FFTWriter<int>, FFTBlock<int>>;
using TransferOutput = BufferedOutput<TransferConfig, int, int, int, int, int>;

void wait_for_host(void *data) {
  static_cast<std::future<void> *>(data)->wait();
}
} // namespace

TEST(OutputTransfer, WritersWaitForCopiesAndCountsAcrossRingWraps) {
  auto beam = std::make_unique<BeamRecorder>();
  auto vis = std::make_unique<VisRecorder>();
  auto eigen = std::make_unique<EigenRecorder>();
  auto fft = std::make_unique<FFTRecorder>();
  auto *beam_records = beam.get();
  auto *vis_records = vis.get();
  auto *eigen_records = eigen.get();
  auto *fft_records = fft.get();
  auto output = std::make_shared<TransferOutput>(
      std::move(beam), std::move(vis), std::move(eigen), std::move(fft));
  int *device;
  ASSERT_EQ(cudaMalloc(&device, 4 * sizeof(int)), cudaSuccess);
  cudaStream_t stream;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);

  for (size_t sequence = 0; sequence < 5; ++sequence) {
    const int offset = 100 * static_cast<int>(sequence);
    const int values[] = {11 + offset, 22 + offset, 33 + offset, 44 + offset};
    ASSERT_EQ(cudaMemcpyAsync(device, values, sizeof(values),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    const auto b = output->register_beam_data_block(sequence, sequence + 1);
    const auto v =
        output->register_visibilities_block(sequence, sequence + 1, 0, 1);
    const auto e =
        output->register_eigendecomposition_data_block(sequence, sequence + 1);
    const auto f = output->register_fft_block(sequence, sequence + 1);
    *static_cast<bool *>(output->get_arrivals_data_landing_pointer(b)) = true;
    *static_cast<int *>(
        output->get_nulled_eigenmode_counts_landing_pointer(e)) = 0;
    output->register_arrivals_transfer_complete(b);

    std::promise<void> release;
    auto gate = release.get_future();
    // Hold the stream before the copies. No completion may publish a block yet.
    EXPECT_EQ(cudaLaunchHostFunc(stream, wait_for_host, &gate), cudaSuccess);
    submit_beam_output(output, b, device, sizeof(int), stream);
    submit_visibilities_output(output, v, device + 1, sizeof(int), stream);
    submit_eigen_output(output, e, device + 2, sizeof(int), device + 3,
                        sizeof(int), stream);
    submit_fft_output(output, f, device, sizeof(int), stream);
    beam_records->drain_ready_blocks();
    vis_records->drain_ready_blocks();
    eigen_records->drain_ready_blocks();
    fft_records->drain_ready_blocks();
    EXPECT_EQ(beam_records->records.size(), sequence);
    EXPECT_EQ(vis_records->records.size(), sequence);
    EXPECT_EQ(eigen_records->records.size(), sequence);
    EXPECT_EQ(fft_records->records.size(), sequence);
    release.set_value();
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    beam_records->drain_ready_blocks();
    EXPECT_EQ(beam_records->records.size(),
              sequence); // Counts are still pending.
    *static_cast<int *>(output->get_beam_counts_landing_pointer(b)) = 7;
    output->register_beam_counts_transfer_complete(b);
    beam_records->drain_ready_blocks();
    vis_records->drain_ready_blocks();
    eigen_records->drain_ready_blocks();
    fft_records->drain_ready_blocks();
    ASSERT_EQ(beam_records->records.size(), sequence + 1);
    ASSERT_EQ(vis_records->records.size(), sequence + 1);
    ASSERT_EQ(eigen_records->records.size(), sequence + 1);
    ASSERT_EQ(fft_records->records.size(), sequence + 1);
    EXPECT_EQ(beam_records->records.back().beam_data, 11 + offset);
    EXPECT_TRUE(beam_records->records.back().arrivals_data);
    EXPECT_EQ(beam_records->records.back().nulled_eigenmode_counts, 7);
    EXPECT_EQ(vis_records->records.back().data, 22 + offset);
    EXPECT_EQ(eigen_records->records.back().eigenvectors, 33 + offset);
    EXPECT_EQ(eigen_records->records.back().eigenvalues, 44 + offset);
    EXPECT_EQ(fft_records->records.back().fft_output, 11 + offset);
    EXPECT_EQ(beam_records->records.back().start_seq_num, sequence);
  }
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  EXPECT_EQ(cudaFree(device), cudaSuccess);
}

TEST(OutputTransfer, MissingWritersSkipCopiesAndCallbacks) {
  auto output =
      std::make_shared<TransferOutput>(nullptr, nullptr, nullptr, nullptr);
  // Invalid source/stream are safe only because each reservation is rejected.
  submit_beam_output(output, output->register_beam_data_block(0, 1), nullptr,
                     sizeof(int), nullptr);
  submit_visibilities_output(output,
                             output->register_visibilities_block(0, 1, 0, 1),
                             nullptr, sizeof(int), nullptr);
  submit_eigen_output(output,
                      output->register_eigendecomposition_data_block(0, 1),
                      nullptr, sizeof(int), nullptr, sizeof(int), nullptr);
  submit_fft_output(output, output->register_fft_block(0, 1), nullptr,
                    sizeof(int), nullptr);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}
