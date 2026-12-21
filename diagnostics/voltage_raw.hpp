#pragma once

#include <algorithm>
#include <cuda_runtime.h>
#include <highfive/H5File.hpp>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <system_error>

namespace voltage_recording {

// v1 consists of six little-endian arrays per block, each padded to a
// 4 KiB boundary. Never count a block before every write has succeeded.
class RawOutput {
  static constexpr size_t alignment = 4096;
  static constexpr size_t capacity = 2 * 1024 * 1024;
  struct alignas(alignment) Scratch {
    unsigned char bytes[capacity];
  };
  std::unique_ptr<Scratch> scratch{new Scratch};
  int fd = -1;

  static size_t padded(size_t n) {
    return (n + alignment - 1) / alignment * alignment;
  }

  static void fail(const char *what) {
    throw std::system_error(errno, std::generic_category(), what);
  }

  void emit(const void *data, size_t size) {
    const auto *p = static_cast<const unsigned char *>(data);
    while (size) {
      const size_t n = std::min(size, capacity);
      const size_t length = padded(n);
      const unsigned char *src = p;
      if (uintptr_t(p) % alignment || n != length) {
        std::memcpy(scratch->bytes, p, n);
        std::memset(scratch->bytes + n, 0, length - n);
        src = scratch->bytes;
      }
      ssize_t written;
      do {
        written = ::write(fd, src, length);
      } while (written < 0 && errno == EINTR);
      if (written < 0)
        fail("voltage O_DIRECT write");
      if (size_t(written) != length)
        throw std::runtime_error("short direct voltage write");
      size -= n;
      p += n;
    }
  }

public:
  RawOutput(const std::string &metadata, HighFive::File &file, size_t ticks,
            size_t streams) {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    auto path = std::filesystem::path(metadata).replace_extension(".raw");
    const size_t packets = ticks / 2;
    size_t offset = 0;
    auto field = [&](const char *name, size_t bytes) {
      file.createAttribute<uint64_t>(std::string("raw_offset_") + name, offset);
      offset += padded(bytes);
    };
    field("packet_time", 8 * packets * 4 * 2 * sizeof(uint64_t));
    field("arrived", 8 * packets * 4);
    field("iq", 8 * ticks * streams * 27 * 2);
    field("scale", 8 * (ticks / 16) * streams * sizeof(float));
    field("fine_valid", 8 * ticks * 4);
    field("first_sample", sizeof(uint64_t));
    file.createAttribute<uint64_t>("raw_block_bytes", offset);
    file.createAttribute<uint64_t>("raw_ticks", ticks);
    file.createAttribute<uint64_t>("raw_streams", streams);
    fd = ::open(path.c_str(),
                O_WRONLY | O_CREAT | O_EXCL | O_DIRECT | O_CLOEXEC, 0666);
    if (fd < 0)
      throw std::system_error(errno, std::generic_category(),
                              "open voltage O_DIRECT output " + path.string());
    std::cout << "Voltage raw O_DIRECT: " << path << " block_bytes=" << offset
              << std::endl;
  }

  RawOutput(const RawOutput &) = delete;
  RawOutput &operator=(const RawOutput &) = delete;
  ~RawOutput() {
    if (fd >= 0)
      ::close(fd);
  }

  void finish() {
    if (::fdatasync(fd))
      fail("sync direct voltage output");
    const int closing = fd;
    fd = -1;
    if (::close(closing))
      fail("close direct voltage output");
  }

  template <class Slot> double append(const Slot &slot) {
    using Clock = std::chrono::steady_clock;
    emit(slot.packet_time.data(), sizeof(slot.packet_time));
    emit(slot.arrived.data(), sizeof(slot.arrived));
    const auto start = Clock::now();
    const auto &iq = slot.output.iq;
    const size_t chunk = iq.size() * sizeof(char2) / 8;
    // Only split on coarse boundaries when each one is already aligned.
    if (chunk % alignment == 0) {
      for (size_t i = 0; i < 8; ++i)
        emit(iq.data() + i * iq.size() / 8, chunk);
    } else {
      emit(iq.data(), chunk * 8);
    }
    const auto end = Clock::now();
    emit(slot.output.scales.data(), slot.output.scales.size() * sizeof(float));
    emit(slot.output.valid.data(), slot.output.valid.size());
    emit(&slot.first_sample, sizeof(slot.first_sample));
    return std::chrono::duration<double, std::milli>(end - start).count();
  }
};

} // namespace voltage_recording
