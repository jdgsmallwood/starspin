#include "spatial/spatial.hpp"
#include <stdexcept>
#include "ccglib/common/precision.h"
#include "ccglib/common/value_type.h"
#include "ccglib/gemm/mma.h"
#include "ccglib/gemm/variant.h"
#include "spatial/ethernet.hpp"
#include "spatial/logging.hpp"
#include "spatial/packet_formats.hpp"
#include "spatial/tensor.hpp"
#include <arpa/inet.h>
#include <atomic>
#include <ccglib/ccglib.hpp>
#include <ccglib/common/complex_order.h>
#include <ccglib/transpose/transpose.h>
#include <complex>
#include <cuComplex.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudawrappers/cu.hpp>
#include <cusolverDn.h>
#include <cusolver_common.h>
#include <exception>
#include <iostream>
#include <library_types.h>
#include <libtcc/Correlator.h>
#include <linux/filter.h>
#include <linux/if_ether.h>
#include <linux/if_packet.h>
#include <net/if.h>
#include <pcap/pcap.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include <highfive/highfive.hpp>
void ccglib_mma(__half *A, __half *B, float *C, const int n_row,
                const int n_col, const int batch_size, int n_inner) {
  if (n_inner == -1) {
    n_inner = n_row;
  }

  // The format of A is n_row x n_col of real parts of matrix and then n_row x
  // n_col of imag parts of matrix.
  cu::init();
  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);

  __half *d_A, *d_B;
  CUDA_CHECK(
      cudaMalloc(&d_A, sizeof(__half) * 2 * n_row * n_inner * batch_size));

  CUDA_CHECK(
      cudaMalloc(&d_B, sizeof(__half) * 2 * n_inner * n_col * batch_size));

  float(*d_C);

  CUDA_CHECK(cudaMalloc(&d_C, sizeof(float) * 2 * n_row * n_col * batch_size));
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  CUDA_CHECK(cudaMemcpyAsync(d_A, A,
                             sizeof(__half) * 2 * n_row * n_inner * batch_size,
                             cudaMemcpyDefault, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_B, B,
                             sizeof(__half) * 2 * n_inner * n_col * batch_size,
                             cudaMemcpyDefault, stream));

  CUdevice cu_device;
  cuDeviceGet(&cu_device, 0);
  ccglib::mma::GEMM gemm_mma(batch_size, n_row, n_col, n_inner, cu_device,
                             stream, ccglib::ValueType::float16,
                             ccglib::mma::basic);

  gemm_mma.Run((CUdeviceptr)d_A, (CUdeviceptr)d_B, (CUdeviceptr)d_C);
  CUDA_CHECK(cudaMemcpyAsync(C, d_C,
                             sizeof(float) * 2 * n_row * n_col * batch_size,
                             cudaMemcpyDeviceToHost, stream));

  CUDA_CHECK(cudaStreamSynchronize(stream));

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
}

void ccglib_mma_opt(__half *A, __half *B, float *C, const int n_row,
                    const int n_col, const int batch_size, int n_inner,
                    const int tile_size_x, const int tile_size_y) {
  if (n_inner == -1) {
    n_inner = n_row;
  }

  // The format of A is n_row x n_col of real parts of matrix and then n_row x
  // n_col of imag parts of matrix.
  cu::init();
  cu::Device device(0);
  cu::Context context(CU_CTX_SCHED_BLOCKING_SYNC, device);

  __half *d_A, *d_B, *d_A_T, *d_B_T;
  CUDA_CHECK(
      cudaMalloc(&d_A, sizeof(__half) * 2 * n_row * n_inner * batch_size));
  CUDA_CHECK(
      cudaMalloc(&d_B, sizeof(__half) * 2 * n_inner * n_col * batch_size));
  CUDA_CHECK(
      cudaMalloc(&d_A_T, sizeof(__half) * 2 * n_row * n_inner * batch_size));
  CUDA_CHECK(
      cudaMalloc(&d_B_T, sizeof(__half) * 2 * n_inner * n_col * batch_size));
  float *d_C;

  CUDA_CHECK(cudaMalloc(&d_C, sizeof(float) * 2 * n_row * n_col * batch_size));
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  CUDA_CHECK(cudaMemcpyAsync(d_A, A,
                             sizeof(__half) * 2 * n_row * n_inner * batch_size,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_B, B,
                             sizeof(__half) * 2 * n_inner * n_col * batch_size,
                             cudaMemcpyHostToDevice, stream));

  CUdevice cu_device;
  cuDeviceGet(&cu_device, 0);

  ccglib::transpose::Transpose transpose_A(
      batch_size, n_row, n_inner, tile_size_x, tile_size_y,
      ccglib::Precision(ccglib::ValueType::float16).GetInputBits(), cu_device,
      stream, ccglib::ComplexAxisLocation::complex_planar);

  transpose_A.Run((CUdeviceptr)d_A, (CUdeviceptr)d_A_T);

  ccglib::transpose::Transpose transpose_B(
      batch_size, n_inner, n_col, tile_size_x, tile_size_y,
      ccglib::Precision(ccglib::ValueType::float16).GetInputBits(), cu_device,
      stream, ccglib::ComplexAxisLocation::complex_planar);

  transpose_B.Run((CUdeviceptr)d_B, (CUdeviceptr)d_B_T);

  ccglib::mma::GEMM gemm_mma(batch_size, n_row, n_col, n_inner, cu_device,
                             stream, ccglib::ValueType::float16,
                             ccglib::mma::opt);

  gemm_mma.Run((CUdeviceptr)d_A_T, (CUdeviceptr)d_B_T, (CUdeviceptr)d_C);
  CUDA_CHECK(cudaMemcpyAsync(C, d_C,
                             sizeof(float) * 2 * n_row * n_col * batch_size,
                             cudaMemcpyDeviceToHost, stream));

  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaStreamDestroy(stream);
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
}

KernelSocketPacketCapture::KernelSocketPacketCapture(
    std::string &ifname, int port, int buffer_size, int recv_buffer_size,
    int busy_poll_us, int thread_id, int nr_threads)
    : ifname(ifname), port(port), buffer_size(buffer_size),
      recv_buffer_size(recv_buffer_size), thread_id_(thread_id),
      nr_threads_(nr_threads) {

  INFO_LOG("UDP Server starting on port {} iface {} thread {}/{} "
           "(recv_buf={} MB, busy_poll={}us)",
           port, ifname, thread_id, nr_threads,
           recv_buffer_size / (1024 * 1024), busy_poll_us);

  sockfd = socket(AF_INET, SOCK_DGRAM, 0);
  if (sockfd < 0) {
    perror("socket");
    throw std::runtime_error("failed to create UDP socket");
  }

  int reuse = 1;
  setsockopt(sockfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  // SO_REUSEPORT allows multiple sockets on the same port (one per capture
  // thread).  With libVMA each such socket gets its own receive ring,
  // eliminating internal VMA locking when threads receive concurrently.
  if (nr_threads > 1) {
    setsockopt(sockfd, SOL_SOCKET, SO_REUSEPORT, &reuse, sizeof(reuse));
  }

  if (!ifname.empty()) {
    if (setsockopt(sockfd, SOL_SOCKET, SO_BINDTODEVICE, ifname.c_str(),
                   ifname.size()) < 0) {
      perror("SO_BINDTODEVICE");
    }
  }

  // Receive buffer: set early (before bind) so it is in effect from the first
  // packet.  The kernel silently caps at net.core.rmem_max — raise that sysctl
  // on the observing machine if drops appear (SO_RXQ_OVFL counter).
  setsockopt(sockfd, SOL_SOCKET, SO_RCVBUF, &recv_buffer_size,
             sizeof(recv_buffer_size));

  // Enable the per-socket kernel drop counter so get_packets() can expose it.
  int one = 1;
  setsockopt(sockfd, SOL_SOCKET, SO_RXQ_OVFL, &one, sizeof(one));

  // 1-second receive timeout so the shutdown path isn't stuck in recvmmsg.
  struct timeval tv {
    1, 0
  };
  setsockopt(sockfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  if (busy_poll_us > 0) {
    if (setsockopt(sockfd, SOL_SOCKET, SO_BUSY_POLL, &busy_poll_us,
                   sizeof(busy_poll_us)) < 0) {
      INFO_LOG("SO_BUSY_POLL not supported on this kernel — ignored");
    }
  }

  memset(&server_addr, 0, sizeof(server_addr));
  server_addr.sin_family = AF_INET;
  server_addr.sin_addr.s_addr = INADDR_ANY;
  server_addr.sin_port = htons(port);

  if (bind(sockfd, (struct sockaddr *)&server_addr, sizeof(server_addr)) < 0) {
    perror("bind");
    close(sockfd);
    throw std::runtime_error("failed to bind UDP socket");
  }

  // Log the actual receive buffer size the kernel granted (may be capped).
  int actual = 0;
  socklen_t optlen = sizeof(actual);
  if (getsockopt(sockfd, SOL_SOCKET, SO_RCVBUF, &actual, &optlen) == 0) {
    INFO_LOG("SO_RCVBUF granted: {} KB (requested {} MB)", actual / 1024,
             recv_buffer_size / (1024 * 1024));
  }

  INFO_LOG("Listening on 0.0.0.0:{}", port);
}

KernelSocketPacketCapture::~KernelSocketPacketCapture() { close(sockfd); }

PCAPPacketCapture::PCAPPacketCapture(const std::string &pcap_filename,
                                     bool loop, uint64_t seq_jump_per_packet)
    : filename_(pcap_filename), loop_(loop),
      seq_jump_per_packet_(seq_jump_per_packet) {

  char errbuf[PCAP_ERRBUF_SIZE];
  pcap_t *test_handle = pcap_open_offline(filename_.c_str(), errbuf);
  if (!test_handle) {
    throw std::runtime_error("Failed to open PCAP file '" + filename_ +
                             "': " + std::string(errbuf));
  }
  pcap_close(test_handle);

  INFO_LOG("PCAP file '{}' opened successfully", filename_);
  if (loop_) {
    INFO_LOG("Looping enabled - will replay file continuously");
    if (seq_jump_per_packet_ > 0) {
      INFO_LOG("Sequence numbers will be adjusted with jump of {} per packet",
               seq_jump_per_packet_);
    }
  }
}

PCAPPacketCapture::~PCAPPacketCapture() {
  INFO_LOG("PCAPPacketCapture destructor called");
}

PCAPMultiFPGAPacketCapture::PCAPMultiFPGAPacketCapture(
    const std::string &pcap_filename, bool loop, int num_fpgas,
    uint64_t seq_jump_per_packet)
    : filename_(pcap_filename), loop_(loop), num_fpgas(num_fpgas),
      seq_jump_per_packet_(seq_jump_per_packet) {

  char errbuf[PCAP_ERRBUF_SIZE];
  pcap_t *test_handle = pcap_open_offline(filename_.c_str(), errbuf);
  if (!test_handle) {
    throw std::runtime_error("Failed to open PCAP file '" + filename_ +
                             "': " + std::string(errbuf));
  }
  pcap_close(test_handle);

  INFO_LOG("PCAP file '{}' opened successfully", filename_);
  if (loop_) {
    INFO_LOG("Looping enabled - will replay file continuously");
    if (seq_jump_per_packet_ > 0) {
      INFO_LOG("Sequence numbers will be adjusted with jump of {} per packet",
               seq_jump_per_packet_);
    }
  }
}

PCAPMultiFPGAPacketCapture::~PCAPMultiFPGAPacketCapture() {
  INFO_LOG("PCAPMultiFPGAPacketCapture destructor called");
}
