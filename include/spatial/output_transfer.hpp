#pragma once

#include "spatial/output.hpp"
#include <memory>

namespace output_transfer_detail {
using LandingPointer = void *(Output::*)(size_t);
using Completion = void (Output::*)(size_t);

struct PendingTransfer {
  std::shared_ptr<Output> output;
  size_t block;
  Completion complete;
};

inline void complete_transfer(void *data) {
  std::unique_ptr<PendingTransfer> transfer(
      static_cast<PendingTransfer *>(data));
  ((*transfer->output).*transfer->complete)(transfer->block);
}

inline void notify_after_transfer(const std::shared_ptr<Output> &output,
                                  size_t block, cudaStream_t stream,
                                  Completion complete) {
  auto transfer = std::make_unique<PendingTransfer>(
      PendingTransfer{output, block, complete});
  CUDA_CHECK(cudaLaunchHostFunc(stream, complete_transfer, transfer.get()));
  transfer.release();
}

inline void submit(const std::shared_ptr<Output> &output, size_t block,
                   const void *source, size_t bytes, cudaStream_t stream,
                   LandingPointer landing, Completion complete) {
  if (block == std::numeric_limits<size_t>::max())
    return;
  CUDA_CHECK(cudaMemcpyAsync(((*output).*landing)(block), source, bytes,
                             cudaMemcpyDefault, stream));
  notify_after_transfer(output, block, stream, complete);
}
} // namespace output_transfer_detail

// The block is already reserved. Arrival flags must be copied before releasing
// ingest input; adaptive counts retain their separate completion step.
inline void submit_beam_output(const std::shared_ptr<Output> &output,
                               size_t block, const void *source, size_t bytes,
                               cudaStream_t stream) {
  output_transfer_detail::submit(output, block, source, bytes, stream,
                                 &Output::get_beam_data_landing_pointer,
                                 &Output::register_beam_data_transfer_complete);
}

inline void submit_fft_output(const std::shared_ptr<Output> &output,
                              size_t block, const void *source, size_t bytes,
                              cudaStream_t stream) {
  output_transfer_detail::submit(output, block, source, bytes, stream,
                                 &Output::get_fft_landing_pointer,
                                 &Output::register_fft_transfer_complete);
}

inline void submit_visibilities_output(const std::shared_ptr<Output> &output,
                                       size_t block, const void *source,
                                       size_t bytes, cudaStream_t stream) {
  output_transfer_detail::submit(
      output, block, source, bytes, stream,
      &Output::get_visibilities_landing_pointer,
      &Output::register_visibilities_transfer_complete);
}

inline void submit_eigen_output(const std::shared_ptr<Output> &output,
                                size_t block, const void *eigenvectors,
                                size_t eigenvector_bytes,
                                const void *eigenvalues,
                                size_t eigenvalue_bytes, cudaStream_t stream) {
  if (block == std::numeric_limits<size_t>::max())
    return;
  CUDA_CHECK(cudaMemcpyAsync(
      output->get_eigenvectors_data_landing_pointer(block), eigenvectors,
      eigenvector_bytes, cudaMemcpyDefault, stream));
  CUDA_CHECK(cudaMemcpyAsync(
      output->get_eigenvalues_data_landing_pointer(block), eigenvalues,
      eigenvalue_bytes, cudaMemcpyDefault, stream));
  output_transfer_detail::notify_after_transfer(
      output, block, stream,
      &Output::register_eigendecomposition_data_transfer_complete);
}
