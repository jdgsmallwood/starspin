#pragma once

#include <highfive/H5File.hpp>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#if defined(__linux__) && defined(H5_HAVE_DIRECT)
#include <H5FDdirect.h>
#include <linux/magic.h>
#include <sys/vfs.h>
#endif

namespace spatial {

// Select the driver before creating a file. Never retry a failed write with
// a second driver: doing so could truncate an incomplete observation.
inline HighFive::FileAccessProps stream_file_access(const std::string &path) {
  const char *setting = std::getenv("STARSPIN_HDF5_IO");
  const std::string mode = setting ? setting : "auto";
  if (mode != "auto" && mode != "direct" && mode != "buffered")
    throw std::invalid_argument(
        "STARSPIN_HDF5_IO must be auto, direct or buffered");
  auto access = HighFive::FileAccessProps::Empty();
#if defined(__linux__) && defined(H5_HAVE_DIRECT)
  auto parent = std::filesystem::path(path).parent_path();
  struct statfs fs {};
  const bool local_disk =
      statfs(parent.empty() ? "." : parent.c_str(), &fs) == 0 &&
      (fs.f_type == EXT4_SUPER_MAGIC || fs.f_type == XFS_SUPER_MAGIC);
  if (mode == "direct" || (mode == "auto" && local_disk)) {
    constexpr size_t alignment = 4096;
    if (H5Pset_fapl_direct(access.getId(), alignment, alignment,
                           16 * 1024 * 1024) < 0 ||
        H5Pset_alignment(access.getId(), alignment, alignment) < 0)
      throw std::runtime_error("Cannot configure direct HDF5 output for " +
                               path);
    std::cerr << "HDF5 direct I/O: " << path << '\n';
    return access;
  }
#else
  if (mode == "direct")
    throw std::runtime_error("This build lacks the HDF5 direct driver");
#endif
  std::cerr << "HDF5 buffered I/O: " << path << '\n';
  return access;
}

} // namespace spatial
