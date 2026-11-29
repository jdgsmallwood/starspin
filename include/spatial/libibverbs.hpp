#pragma once

// Raw-packet capture backend using libibverbs (RDMA). Compiled only when CMake
// finds libibverbs and defines HAVE_IBVERBS.
#ifdef HAVE_IBVERBS

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <immintrin.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#ifdef SPATIAL_DIAGNOSTICS
#include <sys/resource.h>
#endif
#include <unistd.h>
#include <vector>

#include "spatial/logging.hpp"
#include "spatial/spatial.hpp"

// Shared RDMA NIC, queue-pair, and UDP flow-steering setup used by
// LibibverbsPacketCapture.
namespace libibverbs_detail {

inline void ibname_to_ethname(const char *ibname, char *ethname,
                              size_t ethname_size) {
  char path[256];
  snprintf(path, sizeof(path), "/sys/class/infiniband/%s/device/net", ibname);

  DIR *dir = opendir(path);
  if (!dir) {
    return;
  }

  struct dirent *entry;
  while ((entry = readdir(dir)) != nullptr) {
    if (entry->d_type == DT_DIR && strcmp(entry->d_name, ".") != 0 &&
        strcmp(entry->d_name, "..") != 0) {
      snprintf(ethname, ethname_size, "%s", entry->d_name);
      closedir(dir);
      return;
    }
  }
  closedir(dir);
}

inline struct ibv_flow *create_udp_flow(ibv_qp *qp, uint16_t udp_dport,
                                        uint32_t src_ip = 0) {
  size_t flow_size =
      sizeof(struct ibv_flow_attr) + sizeof(struct ibv_flow_spec_eth) +
      sizeof(struct ibv_flow_spec_ipv4) + sizeof(struct ibv_flow_spec_tcp_udp);
  void *flow_mem = calloc(1, flow_size);
  if (!flow_mem) {
    return nullptr;
  }

  auto *flow_attr = static_cast<struct ibv_flow_attr *>(flow_mem);
  auto *eth_spec = reinterpret_cast<struct ibv_flow_spec_eth *>(flow_attr + 1);
  auto *ipv4_spec = reinterpret_cast<struct ibv_flow_spec_ipv4 *>(eth_spec + 1);
  auto *udp_spec =
      reinterpret_cast<struct ibv_flow_spec_tcp_udp *>(ipv4_spec + 1);

  flow_attr->type = IBV_FLOW_ATTR_NORMAL;
  flow_attr->size = flow_size;
  flow_attr->priority = 0;
  flow_attr->num_of_specs = 3; // ETH + IPv4 + UDP
  flow_attr->port = 1;
  flow_attr->flags = 0;

  eth_spec->type = IBV_FLOW_SPEC_ETH;
  eth_spec->size = sizeof(struct ibv_flow_spec_eth);

  ipv4_spec->type = IBV_FLOW_SPEC_IPV4;
  ipv4_spec->size = sizeof(struct ibv_flow_spec_ipv4);
  if (src_ip != 0) {
    ipv4_spec->val.src_ip = htonl(src_ip);
    ipv4_spec->mask.src_ip = 0xFFFFFFFF;
  }

  udp_spec->type = IBV_FLOW_SPEC_UDP;
  udp_spec->size = sizeof(struct ibv_flow_spec_tcp_udp);
  udp_spec->val.dst_port = htons(udp_dport);
  udp_spec->mask.dst_port = 0xFFFF;
  udp_spec->val.src_port = 0;
  udp_spec->mask.src_port = 0;

  struct ibv_flow *flow = ibv_create_flow(qp, flow_attr);
  free(flow_mem);
  return flow;
}

inline ibv_qp *init_qp(ibv_context * /*context*/, ibv_pd *pd, ibv_cq *cq,
                       uint32_t max_recv_wr, uint32_t max_recv_sge) {
  ibv_qp_init_attr qp_init_attr = {};
  qp_init_attr.send_cq = cq;
  qp_init_attr.recv_cq = cq;
  qp_init_attr.cap.max_send_wr = 1;
  qp_init_attr.cap.max_recv_wr = max_recv_wr;
  qp_init_attr.cap.max_send_sge = 1;
  qp_init_attr.cap.max_recv_sge = max_recv_sge;
  qp_init_attr.qp_type = IBV_QPT_RAW_PACKET;

  ibv_qp *qp = ibv_create_qp(pd, &qp_init_attr);
  if (!qp) {
    throw std::runtime_error("ibv_create_qp failed: " +
                             std::string(strerror(errno)));
  }

  ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.port_num = 1;
  if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PORT)) {
    ibv_destroy_qp(qp);
    throw std::runtime_error("ibv_modify_qp(INIT) failed: " +
                             std::string(strerror(errno)));
  }

  attr.qp_state = IBV_QPS_RTR;
  if (ibv_modify_qp(qp, &attr, IBV_QP_STATE)) {
    ibv_destroy_qp(qp);
    throw std::runtime_error("ibv_modify_qp(RTR) failed: " +
                             std::string(strerror(errno)));
  }

  attr.qp_state = IBV_QPS_RTS;
  if (ibv_modify_qp(qp, &attr, IBV_QP_STATE)) {
    ibv_destroy_qp(qp);
    throw std::runtime_error("ibv_modify_qp(RTS) failed: " +
                             std::string(strerror(errno)));
  }

  return qp;
}

// Holds the RDMA context, protection domain, completion queue, queue pair, and
// optional receive-steering flow created by setup_qp().
struct QpSetup {
  ibv_context *ctx = nullptr;
  ibv_pd *pd = nullptr;
  ibv_cq *cq = nullptr;
  ibv_qp *qp = nullptr;
  ibv_flow *flow = nullptr;
};

inline QpSetup setup_qp(const std::string &ifname, int port, int num_frames,
                        uint32_t max_recv_sge, bool create_flow = true) {
  int num_devices = 0;
  ibv_device **device_list = ibv_get_device_list(&num_devices);
  if (!device_list) {
    throw std::runtime_error("ibv_get_device_list failed: " +
                             std::string(strerror(errno)));
  }
  ibv_device *dev = nullptr;
  for (int i = 0; i < num_devices; ++i) {
    const char *ibname = ibv_get_device_name(device_list[i]);
    char ethname[256] = {};
    ibname_to_ethname(ibname, ethname, sizeof(ethname));
    DEBUG_LOG("RDMA device {}: {} ({})", i, ibname, ethname);
    if (ifname == ethname) {
      dev = device_list[i];
      break;
    }
  }
  if (!dev) {
    ibv_free_device_list(device_list);
    throw std::runtime_error("No RDMA device backs interface " + ifname);
  }

  QpSetup s;
  s.ctx = ibv_open_device(dev);
  ibv_free_device_list(device_list);
  if (!s.ctx)
    throw std::runtime_error("ibv_open_device failed for " + ifname);

  s.pd = ibv_alloc_pd(s.ctx);
  if (!s.pd) {
    ibv_close_device(s.ctx);
    throw std::runtime_error("ibv_alloc_pd failed for " + ifname);
  }

  // Size the CQ to 4x num_frames so arrival bursts before polling starts cannot
  // overrun the CQ (on mlx5, CQ overrun enters an unrecovered error state).
  s.cq = ibv_create_cq(s.ctx, num_frames * 4, nullptr, nullptr, 0);
  if (!s.cq) {
    ibv_dealloc_pd(s.pd);
    ibv_close_device(s.ctx);
    throw std::runtime_error("ibv_create_cq failed for " + ifname);
  }

  try {
    s.qp = init_qp(s.ctx, s.pd, s.cq, static_cast<uint32_t>(num_frames),
                   max_recv_sge);
    if (create_flow) {
      s.flow = create_udp_flow(s.qp, static_cast<uint16_t>(port));
      if (!s.flow)
        throw std::runtime_error("create_udp_flow failed for " + ifname + ": " +
                                 strerror(errno));
    }
  } catch (...) {
    if (s.flow)
      ibv_destroy_flow(s.flow);
    if (s.qp)
      ibv_destroy_qp(s.qp);
    ibv_destroy_cq(s.cq);
    ibv_dealloc_pd(s.pd);
    ibv_close_device(s.ctx);
    throw;
  }

  return s;
}

inline void stop_qp(QpSetup &s) {
  if (s.flow)
    ibv_destroy_flow(s.flow);
  if (s.qp)
    ibv_destroy_qp(s.qp);
  s.flow = nullptr;
  s.qp = nullptr;
}

inline void teardown_qp(QpSetup &s) {
  stop_qp(s);
  if (s.cq)
    ibv_destroy_cq(s.cq);
  if (s.pd)
    ibv_dealloc_pd(s.pd);
  if (s.ctx)
    ibv_close_device(s.ctx);
}

} // namespace libibverbs_detail

class LibibverbsPacketCapture : public PacketInput {
private:
  void post_staging_recv(uint32_t frame_id) {
    ibv_sge sge = {};
    sge.addr = reinterpret_cast<uintptr_t>(cpu_buffer_ +
                                           static_cast<size_t>(frame_id) * MTU);
    sge.length = MTU;
    sge.lkey = mr_->lkey;

    ibv_recv_wr wr = {};
    wr.wr_id = frame_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;

    ibv_recv_wr *bad_wr = nullptr;
    if (ibv_post_recv(qp_, &wr, &bad_wr)) {
      throw std::runtime_error("ibv_post_recv failed on " + ifname_ + ": " +
                               strerror(errno));
    }
  }

public:
  // Raw-packet capture bound to one NIC (`ifname`), steering UDP traffic for
  // `port` into a RAW_PACKET QP. Supports both CPU staging buffers and
  // zero-copy direct-to-ring receives enabled via arm_zero_copy().
  // `buffer_size` is accepted for constructor parity with
  // KernelSocketPacketCapture.
  LibibverbsPacketCapture(std::string &ifname, int port, int buffer_size,
                          int thread_id = 0, int nr_threads = 1)
      : ifname_(ifname), port_(port), thread_id_(thread_id),
        nr_threads_(nr_threads) {
    (void)buffer_size;

    auto s = libibverbs_detail::setup_qp(ifname_, port_, num_frames,
                                         /*max_recv_sge=*/2);
    ctx_ = s.ctx;
    pd_ = s.pd;
    cq_ = s.cq;
    qp_ = s.qp;
    flow_ = s.flow;

    const size_t buf_bytes = static_cast<size_t>(num_frames) * MTU;
    cpu_buffer_ = static_cast<uint8_t *>(malloc(buf_bytes));
    if (!cpu_buffer_)
      throw std::runtime_error("capture buffer alloc failed for " + ifname_);
    mr_ = ibv_reg_mr(pd_, cpu_buffer_, buf_bytes, IBV_ACCESS_LOCAL_WRITE);
    if (!mr_) {
      free(cpu_buffer_);
      cpu_buffer_ = nullptr;
      throw std::runtime_error("ibv_reg_mr failed for " + ifname_);
    }

    INFO_LOG("libibverbs capture ready on {} (udp port {})", ifname_, port_);
  }

  ~LibibverbsPacketCapture() override {
    libibverbs_detail::QpSetup s{ctx_, pd_, cq_, qp_, flow_};
    // Stop DMA before deregistering MRs; MRs must be deregistered while their
    // PD and context remain valid.
    libibverbs_detail::stop_qp(s);
    if (ring_mr_)
      ibv_dereg_mr(ring_mr_);
    if (header_ring_zc_mr_)
      ibv_dereg_mr(header_ring_zc_mr_);
    if (mr_)
      ibv_dereg_mr(mr_);
    libibverbs_detail::teardown_qp(s);
    if (cpu_buffer_)
      free(cpu_buffer_);
  }

  // Register the ProcessorState packet ring so the NIC DMAs UDP payloads
  // directly into ring slots. Called after ProcessorState allocates its ring.
  void arm_zero_copy(ProcessorStateBase &state) override {
    if (zero_copy_)
      return;
    void *base = state.packet_ring_base_for_thread(thread_id_);
    const size_t bytes = state.packet_ring_bytes_for_thread(thread_id_);
    const size_t stride = state.packet_ring_slot_stride();
    if (!base || bytes == 0 || stride == 0 ||
        state.packet_ring_slot_count() == 0)
      throw std::runtime_error(
          "ibverbs zero-copy requires a ProcessorState packet ring");
    if (state.slot_data_capacity() < 64)
      throw std::runtime_error(
          "ibverbs zero-copy packet ring slot is too small");

    ring_mr_ = ibv_reg_mr(pd_, base, bytes, IBV_ACCESS_LOCAL_WRITE);
    if (!ring_mr_)
      throw std::runtime_error(
          "ibv_reg_mr failed for the ProcessorState packet ring");

    direct_slot_bytes_ = state.slot_data_capacity();
    const size_t slots_per_thread =
        state.packet_ring_slot_count() /
        static_cast<size_t>(std::max(1, nr_threads_));
    active_frames_ =
        static_cast<int>(std::min<size_t>(num_frames, slots_per_thread));
    if (active_frames_ <= 0)
      throw std::runtime_error(
          "packet ring has no slots for this ibverbs capture thread");

    header_ring_zc_.assign(static_cast<size_t>(active_frames_) * kHeaderBytes,
                           0);
    header_ring_zc_mr_ =
        ibv_reg_mr(pd_, header_ring_zc_.data(), header_ring_zc_.size(),
                   IBV_ACCESS_LOCAL_WRITE);
    if (!header_ring_zc_mr_)
      throw std::runtime_error(
          "ibv_reg_mr failed for the zero-copy header ring");

    frame_slot_indices_.resize(active_frames_);
    frame_slot_ptrs_.resize(active_frames_);
    std::vector<void *> ptrs(active_frames_);
    // Capture thread i owns strided ring slots i, i+N, i+2N, ... .
    next_linear_ = static_cast<uint64_t>(thread_id_);
    const int reserved = state.reserve_write_batch_strided(
        thread_id_, next_linear_, active_frames_, ptrs.data(),
        frame_slot_indices_.data());
    if (reserved != active_frames_) {
      throw std::runtime_error(
          "could not reserve initial ibverbs zero-copy ring slots");
    }
    for (int i = 0; i < active_frames_; ++i) {
      frame_slot_ptrs_[i] = ptrs[i];
      post_direct_recv(i, ptrs[i]);
    }
    zero_copy_ = true;
    INFO_LOG(
        "ibverbs zero-copy ring capture armed on {} ({} frames, {} bytes/slot)",
        ifname_, active_frames_, direct_slot_bytes_);
  }

  // Busy-poll CQ completions in batches. In zero-copy mode, commits direct ring
  // slots and reposts replacement WRs; in staging mode, copies completed frames
  // into the ProcessorState ring under producer_mutex.
  void get_packets(ProcessorStateBase &state) override {
    INFO_LOG("libibverbs receiver thread started for {}", ifname_);
    // Pin via SPATIAL_CAPTURE_CPUS when configured; because ibv_poll_cq()
    // busy-spins, unpinned capture threads can contend with NIC softirqs or
    // workers and cause head-of-line blocking.
    {
      const int cpu =
          nth_cpu_from_list(std::getenv("SPATIAL_CAPTURE_CPUS"), thread_id_);
      if (cpu >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu, &cs);
        if (pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) == 0)
          INFO_LOG("ibverbs capture thread {} pinned to CPU {}", thread_id_,
                   cpu);
        else
          INFO_LOG("ibverbs capture thread {}: failed to pin to CPU {}",
                   thread_id_, cpu);
      }
    }
    if (!zero_copy_) {
      // Post initial staging WRs here rather than in the constructor because
      // arm_zero_copy() may enable direct ring receives after construction.
      for (int jframe = 0; jframe < num_frames; ++jframe)
        post_staging_recv(jframe);
    }
    ibv_wc wc[POLL_BATCH];
#ifdef SPATIAL_DIAGNOSTICS
    const bool verbose_diagnostics = state.verbose_diagnostics;
    uint64_t empty_polls = 0;
    uint64_t total_polls = 0;
    uint64_t nonzero_polls = 0;
    uint64_t completed_cqes = 0;
    auto last_diag = std::chrono::steady_clock::now();
#endif
#ifdef SPATIAL_INGEST_TRACE
    uint64_t trace_previous_batch_end = 0;
#endif

    while (state.running.load(std::memory_order_acquire)) {
      int n = ibv_poll_cq(cq_, POLL_BATCH, wc);
#ifdef SPATIAL_DIAGNOSTICS
      if (verbose_diagnostics) {
        ++total_polls;
        const auto now = std::chrono::steady_clock::now();
        if (now - last_diag > std::chrono::seconds(2)) {
          last_diag = now;
          struct rusage usage {};
          getrusage(RUSAGE_THREAD, &usage);
          DEBUG_LOG(
              "DIAG ibverbs {} thread {}: {} polls, {} nonzero, {} empty, "
              "cqes={}, voluntary_cs={}, involuntary_cs={}, received={}",
              ifname_, thread_id_, total_polls, nonzero_polls, empty_polls,
              completed_cqes, usage.ru_nvcsw, usage.ru_nivcsw,
              state.packets_received.load());
        }
      }
#endif
      if (n == 0) {
#ifdef SPATIAL_DIAGNOSTICS
        if (verbose_diagnostics)
          ++empty_polls;
#endif
        continue;
      }
#ifdef SPATIAL_DIAGNOSTICS
      if (verbose_diagnostics && n > 0) {
        ++nonzero_polls;
        completed_cqes += static_cast<uint64_t>(n);
      }
#endif
      if (n < 0) {
        ERROR_LOG("ibv_poll_cq failed on {}", ifname_);
        break;
      }
#ifdef SPATIAL_INGEST_TRACE
      const uint64_t trace_batch_start =
          state.ingest_trace.enabled() ? spatial::IngestTrace::now_ns() : 0;
      if (trace_previous_batch_end &&
          trace_batch_start - trace_previous_batch_end >= 100000)
        state.ingest_trace.record(
            5 + thread_id_, spatial::IngestTrace::ReceiveProgressGap,
            trace_previous_batch_end, trace_batch_start, n);
#endif

      std::unique_lock<std::mutex> staging_lock(state.producer_mutex,
                                                std::defer_lock);
      if (!zero_copy_)
        staging_lock.lock();
      // Retire every completion removed from the CQ before waiting for
      // replacement ring slots so the consumer can free ring space.
      uint32_t frames_to_repost[POLL_BATCH];
      int frames_to_repost_count = 0;
      for (int i = 0; i < n; ++i) {
        const uint32_t jframe = static_cast<uint32_t>(wc[i].wr_id & 0xFFFFFFFF);
        uint8_t *frame = zero_copy_
                             ? static_cast<uint8_t *>(frame_slot_ptrs_[jframe])
                             : cpu_buffer_ + static_cast<size_t>(jframe) * MTU;

        if (wc[i].status != IBV_WC_SUCCESS) {
          ERROR_LOG("ibverbs WC error on {}: {}", ifname_,
                    ibv_wc_status_str(wc[i].status));
          if (zero_copy_) {
            const int ring_index = frame_slot_indices_[jframe];
            state.abandon_write_batch(1, &ring_index);
            frames_to_repost[frames_to_repost_count++] = jframe;
          } else {
            post_staging_recv(jframe);
          }
          continue;
        }

        // wc.byte_len spans all posted SGEs; subtract TOTAL_HDR_SIZE in
        // zero-copy mode where SGE 0 strips Ethernet+IP+UDP headers into
        // header_ring_zc_.
        const int len = static_cast<int>(wc[i].byte_len);
        const int payload_len = zero_copy_ ? (len - TOTAL_HDR_SIZE) : len;

        // Recover source IPv4 address for source-IP FPGA routing.
        struct sockaddr_in addr {};
        addr.sin_family = AF_INET;
        if (zero_copy_) {
          const uint8_t *hdr = header_ring_zc_.data() +
                               static_cast<size_t>(jframe) * kHeaderBytes;
          const IPHeader *ip =
              reinterpret_cast<const IPHeader *>(hdr + sizeof(EthernetHeader));
          addr.sin_addr.s_addr = ip->src_ip;
        } else if (len >= static_cast<int>(sizeof(EthernetHeader) +
                                           sizeof(IPHeader))) {
          const IPHeader *ip = reinterpret_cast<const IPHeader *>(
              frame + sizeof(EthernetHeader));
          addr.sin_addr.s_addr = ip->src_ip;
        }

        if (zero_copy_) {
          const int ring_index = frame_slot_indices_[jframe];
          const int packet_len = std::min<int>(payload_len, direct_slot_bytes_);
          state.commit_write_batch(1, &ring_index, &packet_len, &addr);
          state.packets_received += 1;
          frames_to_repost[frames_to_repost_count++] = jframe;
        } else {
          const int copy_len =
              std::min<int>(len, static_cast<int>(state.slot_data_capacity()));
          std::memcpy(state.get_current_write_pointer(), frame, copy_len);
          state.add_received_packet_metadata(len, addr);
          state.packets_received += 1;
          state.get_next_write_pointer();
          post_staging_recv(jframe);
        }
      }

      for (int i = 0; i < frames_to_repost_count; ++i) {
        const uint32_t jframe = frames_to_repost[i];
        void *replacement = nullptr;
        int replacement_index = -1;
        const auto retry_deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (state.running.load(std::memory_order_acquire)) {
          if (state.reserve_write_batch_strided(thread_id_, next_linear_, 1,
                                                &replacement,
                                                &replacement_index) == 1)
            break;
          if (std::chrono::steady_clock::now() > retry_deadline) {
            ERROR_LOG("TIMEOUT ibverbs {} thread {} stuck reserving "
                      "replacement slot for 3s (next_linear_={}, received={}); "
                      "dropping WR",
                      ifname_, thread_id_, next_linear_,
                      state.packets_received.load());
            break;
          }
          _mm_pause();
        }
        if (replacement == nullptr)
          continue;
        frame_slot_indices_[jframe] = replacement_index;
        frame_slot_ptrs_[jframe] = replacement;
        post_direct_recv(jframe, replacement);
      }
#ifdef SPATIAL_INGEST_TRACE
      if (trace_batch_start) {
        trace_previous_batch_end = spatial::IngestTrace::now_ns();
        if (trace_previous_batch_end - trace_batch_start >= 100000)
          state.ingest_trace.record(
              5 + thread_id_, spatial::IngestTrace::ReceiveBatch,
              trace_batch_start, trace_previous_batch_end, n);
      }
#endif
    }
    if (zero_copy_) {
      // Release uncommitted ring slots owned by outstanding receives before
      // shutdown drain.
      for (int i = 0; i < active_frames_; ++i)
        state.abandon_write_batch(1, &frame_slot_indices_[i]);
    }
    INFO_LOG("libibverbs receiver thread exiting for {}", ifname_);
  }

private:
  // Post two SGEs so Ethernet+IP+UDP headers land in header_ring_zc_ and only
  // the UDP payload lands in the ring slot, matching downstream parsers.
  void post_direct_recv(int frame_id, void *slot) {
    ibv_sge sge[2] = {};
    sge[0].addr = reinterpret_cast<uintptr_t>(
        header_ring_zc_.data() + static_cast<size_t>(frame_id) * kHeaderBytes);
    sge[0].length = static_cast<uint32_t>(TOTAL_HDR_SIZE);
    sge[0].lkey = header_ring_zc_mr_->lkey;
    sge[1].addr = reinterpret_cast<uintptr_t>(slot);
    sge[1].length = static_cast<uint32_t>(direct_slot_bytes_);
    sge[1].lkey = ring_mr_->lkey;
    ibv_recv_wr wr = {};
    wr.wr_id = static_cast<uint64_t>(frame_id);
    wr.sg_list = sge;
    wr.num_sge = 2;
    ibv_recv_wr *bad_wr = nullptr;
    if (ibv_post_recv(qp_, &wr, &bad_wr)) {
      throw std::runtime_error("ibv_post_recv(direct) failed on " + ifname_ +
                               ": " + strerror(errno));
    }
  }

  std::string ifname_;
  int port_ = 0;
  ibv_context *ctx_ = nullptr;
  ibv_pd *pd_ = nullptr;
  ibv_cq *cq_ = nullptr;
  ibv_qp *qp_ = nullptr;
  ibv_flow *flow_ = nullptr;
  ibv_mr *mr_ = nullptr;
  uint8_t *cpu_buffer_ = nullptr;
  ibv_mr *ring_mr_ = nullptr;
  size_t direct_slot_bytes_ = 0;
  // Per-frame landing zone for Ethernet+IP+UDP headers in zero-copy mode so
  // concurrent completions in a poll batch do not overwrite each other's
  // source IP before get_packets() reads it.
  static constexpr int kHeaderBytes = 64; // >= 42 (eth+ip+udp), rounded up
  std::vector<uint8_t> header_ring_zc_;
  ibv_mr *header_ring_zc_mr_ = nullptr;
  bool zero_copy_ = false;
  int active_frames_ = num_frames;
  int thread_id_ = 0;
  int nr_threads_ = 1;
  uint64_t next_linear_ = 0;
  std::vector<int> frame_slot_indices_;
  std::vector<void *> frame_slot_ptrs_;

  static constexpr int MTU = 9216;          // >= max jumbo frame, 64B aligned
  static constexpr int TOTAL_HDR_SIZE = 42; // eth(14)+ip(20)+udp(8)
  static constexpr int num_frames = 1024;   // pre-posted recv WRs per QP
  static constexpr int POLL_BATCH = 64;     // completions polled per batch
};

#endif // HAVE_IBVERBS
