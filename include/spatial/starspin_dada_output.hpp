#pragma once

#include "spatial/output.hpp"
#include <charconv>
#include <condition_variable>
#include <dada_hdu.h>
#include <mutex>
#include <string_view>

inline key_t parse_vis_dada_key(std::string_view value) {
  if (value.substr(0, 2) == "0x" || value.substr(0, 2) == "0X")
    value.remove_prefix(2);
  uint32_t key = 0;
  const auto end = value.data() + value.size();
  const auto result = std::from_chars(value.data(), end, key, 16);
  if (result.ec != std::errc{} || result.ptr != end || key == 0)
    throw std::invalid_argument(
        "--vis-dada-key requires a nonzero 32-bit hexadecimal key");
  return static_cast<key_t>(key);
}

// Starspin submits the GPU payload through its usual Output transfer. One
// ipcio block is open at a time, including while CUDA is copying into it.
template <typename Config>
class StarspinDadaOutput final : public BufferedOutput<Config> {
  using Prefix = std::array<uint64_t, 4>;
  static constexpr size_t bytes =
      sizeof(Prefix) + sizeof(typename Config::VisibilitiesOutputType);
  multilog_t *log_ = nullptr;
  dada_hdu_t *hdu_ = nullptr;
  bool connected_ = false, locked_ = false;
  std::mutex mutex_;
  std::condition_variable published_;
  char *block_ = nullptr;
  bool publish_failed_ = false;

  StarspinDadaOutput()
      : BufferedOutput<Config>(nullptr, nullptr, nullptr, nullptr) {}

public:
  StarspinDadaOutput(key_t key, const std::string &metadata)
      : StarspinDadaOutput() {
    log_ = multilog_open("starspin", 0);
    if (!log_)
      throw std::runtime_error("could not create PSRDADA log");
    multilog_add(log_, stderr);
    hdu_ = dada_hdu_create(log_);
    if (!hdu_)
      throw std::runtime_error("could not create PSRDADA HDU");
    dada_hdu_set_key(hdu_, key);
    if (dada_hdu_connect(hdu_) < 0)
      throw std::runtime_error("could not connect to visibility ring");
    connected_ = true;
    auto *data = reinterpret_cast<ipcbuf_t *>(hdu_->data_block);
    if (ipcbuf_get_bufsz(data) != bytes)
      throw std::runtime_error("visibility ring requires -b " +
                               std::to_string(bytes));
    const size_t header_size = ipcbuf_get_bufsz(hdu_->header_block);
    if (metadata.size() >= header_size)
      throw std::runtime_error("visibility ring requires -a of at least " +
                               std::to_string(metadata.size() + 1));
    if (dada_hdu_lock_write(hdu_) < 0)
      throw std::runtime_error("could not lock visibility ring");
    locked_ = true;
    char *header = ipcbuf_get_next_write(hdu_->header_block);
    if (!header)
      throw std::runtime_error("could not reserve visibility header");
    std::memset(header, 0, header_size);
    std::memcpy(header, metadata.data(), metadata.size());
    if (ipcbuf_mark_filled(hdu_->header_block, header_size) < 0)
      throw std::runtime_error("could not publish visibility header");
  }

  size_t register_visibilities_block(size_t first, size_t last, int missing,
                                     int total) override {
    std::unique_lock<std::mutex> lock(mutex_);
    published_.wait(lock, [&] { return block_ == nullptr; });
    if (publish_failed_)
      throw std::runtime_error("could not publish visibility block");
    uint64_t id;
    block_ = ipcio_open_block_write(hdu_->data_block, &id);
    if (!block_)
      throw std::runtime_error("could not open visibility block");
    const Prefix prefix{first, last, static_cast<uint64_t>(missing),
                        static_cast<uint64_t>(total)};
    CUDA_CHECK(
        cudaMemcpy(block_, prefix.data(), sizeof(prefix), cudaMemcpyDefault));
    return id;
  }

  void *get_visibilities_landing_pointer(size_t) override {
    return block_ + sizeof(Prefix);
  }

  void register_visibilities_transfer_complete(size_t) override {
    std::lock_guard<std::mutex> lock(mutex_);
    publish_failed_ = ipcio_close_block_write(hdu_->data_block, bytes) < 0;
    block_ = nullptr;
    published_.notify_one();
  }

  // Called after ObservingRun drains CUDA callbacks and the final integration.
  void finish() {
    if (locked_) {
      locked_ = false;
      if (dada_hdu_unlock_write(hdu_) < 0 || publish_failed_)
        throw std::runtime_error("could not finish visibility ring");
    }
  }

  ~StarspinDadaOutput() override {
    if (locked_ && dada_hdu_unlock_write(hdu_) < 0)
      std::cerr << "Could not unlock visibility ring\n";
    if (connected_)
      dada_hdu_disconnect(hdu_);
    if (hdu_)
      dada_hdu_destroy(hdu_);
    if (log_)
      multilog_close(log_);
  }
};
