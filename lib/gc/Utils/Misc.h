//===-- Misc.h - Miscellaneous utilities ------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cassert>
#include <cstdlib>
#include <string>
#include <type_traits>

#include <llvm/ADT/StringRef.h>

#if GC_ENABLE_XEGPU
#include <mlir/Target/LLVM/XeVM/Utils.h>
#endif

#include "gc/Utils/Log.h"

#if GC_ENABLE_XEGPU
template <typename T, typename = void>
struct HasGpuCompilerInfo : std::false_type {};
template <typename T>
struct HasGpuCompilerInfo<T, std::void_t<decltype(T::getCompilerInfo())>>
    : std::true_type {};

template <typename T> llvm::StringRef getGpuCompilerInfoImpl() {
  if constexpr (HasGpuCompilerInfo<T>::value) {
    static const std::string inf = []() {
      auto i = T::getCompilerInfo();
      if (i.empty()) gcLogE("Unknown GPU compiler version!");
      else gcLogD("GPU compiler: ", i);
      return std::string(i.data(), i.size());
    }();
    return inf;
  }
  return {};
}

inline llvm::StringRef getGpuCompilerInfo() {
  return getGpuCompilerInfoImpl<mlir::xevm::SerializeGPUModuleBase>();
}
#else
inline llvm::StringRef getGpuCompilerInfo() { return {}; }
#endif

template <typename T = const char *>
T gcGetEnv(const char *name, T defaultValue = T()) {
  auto env = std::getenv(name);
  if (!env) return defaultValue;

  if constexpr (std::is_same_v<T, const char *>) {
    return env;
  } else if constexpr (std::is_same_v<T, bool>) {
    return env[0] != '\0' && env[0] != '0';
  } else if constexpr (std::is_convertible_v<llvm::StringRef, T>) {
    return (T)llvm::StringRef(env);
  } else if constexpr (std::is_integral_v<T>) {
    return static_cast<T>(std::atoi(env));
  } else if constexpr (std::is_floating_point_v<T>) {
    return static_cast<T>(std::atof(env));
  } else {
    static_assert(std::is_same_v<T, void>, "Unsupported type");
  }
}
