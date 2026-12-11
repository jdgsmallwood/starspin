#pragma once

#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace {

std::string spatial_mathdx_include_dir() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void *>(&spatial_mathdx_include_dir),
             &info) == 0) {
    throw std::runtime_error("Cannot locate the installed MathDx helper");
  }
  return (std::filesystem::canonical(info.dli_fname).parent_path() / ".." /
          "include")
      .lexically_normal()
      .string();
}

} // namespace
