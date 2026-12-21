#pragma once

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <memory>
#include <limits>
#include <new>

namespace cuda_util {

// Allocate once per output slot. Touch the whole aligned mapping before CUDA
// pins it, so Linux can allocate transparent huge pages on the first fault.
class TransferStorage {
  static constexpr size_t huge = 2 * 1024 * 1024;

  size_t mapped = 0;
  void *base = nullptr;

protected:
  void *ptr = nullptr;

private:
  bool backed_by_thp() const {
    std::ifstream maps("/proc/self/smaps");
    std::string line;
    bool found = false;
    while (std::getline(maps, line)) {
      unsigned long start, end, kb;
      if (std::sscanf(line.c_str(), "%lx-%lx", &start, &end) == 2)
        found = start == reinterpret_cast<uintptr_t>(ptr);
      if (found && std::sscanf(line.c_str(), "AnonHugePages: %lu", &kb) == 1)
        return kb * 1024 == mapped - 2 * huge;
    }
    return false;
  }

public:
  explicit TransferStorage(size_t bytes, bool request_thp) {
    if (!bytes || bytes > std::numeric_limits<size_t>::max() - 3 * huge)
      throw std::bad_array_new_length();
    if (request_thp) {
      const size_t span = (bytes + huge - 1) / huge * huge;
      mapped = span + 2 * huge;
      // Guard pages isolate the mapping for per-buffer accounting in smaps.
      base =
          mmap(nullptr, mapped, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (base != MAP_FAILED) {
        ptr = reinterpret_cast<void *>(
            (reinterpret_cast<uintptr_t>(base) + huge) &
            ~(uintptr_t(huge) - 1));
        if (!mprotect(ptr, span, PROT_READ | PROT_WRITE) &&
            !madvise(ptr, span, MADV_HUGEPAGE)) {
          // Exclude DMA memory from child processes and avoid copy-on-write
          // splits of pinned huge pages when helpers fork during startup.
          (void)madvise(ptr, span, MADV_DONTFORK);
          std::memset(ptr, 0, span);
          // Linux 6.1+ can collapse a first touch that fell back to small
          // pages. Request this before pinning. Older kernels return EINVAL.
          if (span <= 64 * 1024 * 1024 && !backed_by_thp()) {
            constexpr int collapse = 25; // MADV_COLLAPSE in the Linux UAPI
            (void)madvise(ptr, span, collapse);
          }
          if (cudaHostRegister(ptr, span, cudaHostRegisterDefault) ==
              cudaSuccess) {
            std::fprintf(stderr,
                         "Output buffer %zu bytes, registered with THP=%d\n",
                         span, int(backed_by_thp()));
            return;
          }
          cudaGetLastError();
        }
        munmap(base, mapped);
      }
      base = nullptr;
    }
    void *fallback = nullptr;
    auto result = cudaHostAlloc(&fallback, bytes, cudaHostAllocDefault);
    if (result != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(result));
    ptr = fallback;
    if (request_thp)
      std::fprintf(stderr, "Output buffer %zu bytes, CUDA pinned fallback\n",
                   bytes);
  }

  TransferStorage(const TransferStorage &) = delete;
  TransferStorage &operator=(const TransferStorage &) = delete;
  ~TransferStorage() {
    if (base) {
      cudaHostUnregister(ptr);
      munmap(base, mapped);
    } else {
      cudaFreeHost(ptr);
    }
  }

  bool huge_pages() const { return base && backed_by_thp(); }
};

// Writer ring slots have constructors that initialise sequence and ready flags.
// Own the mapping separately so partial construction also releases CUDA pins.
template <typename T> class TransferBuffer : private TransferStorage {
  const size_t count;
  static size_t bytes(size_t n) {
    if (n > std::numeric_limits<size_t>::max() / sizeof(T))
      throw std::bad_array_new_length();
    return n * sizeof(T);
  }

public:
  explicit TransferBuffer(size_t n, bool request_thp = true)
      : TransferStorage(bytes(n), request_thp), count(n) {
    std::uninitialized_value_construct_n(data(), count);
  }
  ~TransferBuffer() { std::destroy_n(data(), count); }
  using TransferStorage::huge_pages;
  size_t size() const { return count; }
  T *data() { return static_cast<T *>(ptr); }
  const T *data() const { return static_cast<const T *>(ptr); }
  T &operator[](size_t i) { return data()[i]; }
  const T &operator[](size_t i) const { return data()[i]; }
};
} // namespace cuda_util
