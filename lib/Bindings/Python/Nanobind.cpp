//===-- Nanobind.cpp - Python bindings ------------------------*- C++ -*-===--//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/MathExtras.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "gc/GpuCompiler.h"
#include "gc/Runtime/ZeGpuRuntime.h"
#include "gc/Utils/Misc.h"

namespace nb = nanobind;
using namespace gc::gpu;

using HostArray = nb::ndarray<nb::numpy, nb::c_contig, nb::device::cpu>;

static bool isArray(const nb::object &obj) {
  HostArray array;
  return nb::try_cast(obj, array, false);
}

static bool isTensor(const nb::object &obj) {
  static nb::object torchTensor = []() -> nb::object {
    try {
      return nb::module_::import_("torch").attr("Tensor");
    } catch (...) {
      return nb::none();
    }
  }();
  return !torchTensor.is_none() && nb::isinstance(obj, torchTensor);
}

static size_t tensorSize(const nb::object &tensor) {
  if (isArray(tensor)) return nb::cast<HostArray>(tensor).nbytes();
  if (!isTensor(tensor)) {
    throw std::invalid_argument(
        "Expected a tensor or writable C-contiguous NumPy array!");
  }
  return nb::cast<size_t>(tensor.attr("element_size")()) *
         nb::cast<size_t>(tensor.attr("nelement")());
}

static ZeGpuRuntime *getRuntime() {
  if (auto runtime = ZeGpuRuntime::get()) return runtime;
  throw std::runtime_error("No suitable GPU device found");
}

struct Profiler {
  // Kind, name, begin, end
  using Events = std::vector<
      std::tuple<std::string_view, std::string, uint64_t, uint64_t>>;

  // Set while profiling is active. Must outlive impl, which reports to it.
  std::optional<Events> events;
  std::unique_ptr<GpuRuntimeProfiler> impl;

  // Returns the profiler of the current thread or nullptr if disabled.
  static Profiler *get() {
    // Checked here to not initialize the runtime if profiling is disabled.
    thread_local Profiler profiler{std::nullopt,
                                   gcGetEnv<bool>("GC_GPURT_PROFILE")
                                       ? getRuntime()->createProfiler()
                                       : nullptr};
    return profiler.impl ? &profiler : nullptr;
  }

  // start() and stop() run without the GIL.
  uint64_t start() {
    if (events)
      throw std::runtime_error("Profiling is already active on this thread");
    auto time = impl->start([this](const GpuRuntimeEvent &event) {
      events->emplace_back(kindName(event.kind), event.name, event.begin,
                           event.end);
    });
    events.emplace();
    return time;
  }

  std::tuple<uint64_t, Events> stop() {
    if (!events)
      throw std::runtime_error("Profiling is not active on this thread");
    auto time = impl->stop();
    return {time, *std::exchange(events, std::nullopt)};
  }

private:
  static std::string_view kindName(GpuRuntimeEvent::Kind kind) {
    switch (kind) {
    case GpuRuntimeEvent::Kind::KernelCreate:
      return "KernelCreate";
    case GpuRuntimeEvent::Kind::KernelLaunch:
      return "KernelLaunch";
    case GpuRuntimeEvent::Kind::KernelRun:
      return "KernelRun";
    case GpuRuntimeEvent::Kind::MemoryAlloc:
      return "MemoryAlloc";
    case GpuRuntimeEvent::Kind::MemoryCopy:
      return "MemoryCopy";
    case GpuRuntimeEvent::Kind::MemoryFree:
      return "MemoryFree";
    }
    return {};
  }
};

struct Usm {
  void *ptr{nullptr};
  size_t size{0};
  llvm::SmallVector<int64_t> shape;
  llvm::SmallVector<int64_t> strides;

  Usm() = default;

  Usm(size_t size, bool shared = false) : size(size) {
    auto runtime = getRuntime();
    ptr =
        shared ? runtime->allocShared(size, 0) : runtime->allocDevice(size, 0);
    if (!ptr && size) throw std::bad_alloc();
  }

  explicit Usm(const nb::object &tensor, bool shared = false)
      : Usm(tensorSize(tensor), shared) {
    if (isArray(tensor)) {
      auto array = nb::cast<HostArray>(tensor);
      for (size_t axis = 0; axis < array.ndim(); ++axis) {
        shape.push_back(array.shape(axis));
        strides.push_back(array.stride(axis));
      }
      copyFrom(array.data(), size);
      return;
    }
    nb::object cpu = tensor.attr("cpu")().attr("contiguous")();
    setLayout(cpu);
    auto addr = nb::cast<uintptr_t>(cpu.attr("data_ptr")());
    copyFrom(reinterpret_cast<void *>(addr), size);
  }

  Usm(const nb::object &tensor, const std::vector<int64_t> &logicalShape,
      const std::vector<int64_t> &logicalStrides, unsigned elementBits,
      bool shared = false) {
    if (!isArray(tensor))
      throw std::invalid_argument("Explicit layouts require a NumPy array");
    auto array = nb::cast<HostArray>(tensor);
    if (logicalShape.empty() || logicalShape.size() != logicalStrides.size())
      throw std::invalid_argument(
          "Shape and strides must have the same nonzero rank");
    if ((elementBits == 4 && array.dtype() != nb::dtype<uint8_t>()) ||
        (elementBits != 4 && elementBits != array.dtype().bits) ||
        elementBits == 0 || array.dtype().lanes != 1)
      throw std::invalid_argument(
          "Element width does not match the storage dtype");
    size_t extent = 1;
    bool empty = false;
    for (size_t axis = 0; axis < logicalShape.size(); ++axis) {
      if (logicalShape[axis] < 0 || logicalStrides[axis] < 0)
        throw std::invalid_argument("Shape and strides must be nonnegative");
      empty |= logicalShape[axis] == 0;
      size_t count = logicalShape[axis] > 0 ? logicalShape[axis] - 1 : 0;
      size_t stride = logicalStrides[axis];
      if (stride &&
          count > (std::numeric_limits<size_t>::max() - extent) / stride)
        throw std::invalid_argument("Tensor layout is too large");
      extent += count * stride;
    }
    if (empty) extent = 0;
    size_t storageSize = array.nbytes();
    if (extent > std::numeric_limits<size_t>::max() / elementBits ||
        llvm::divideCeil(extent * elementBits, 8) != storageSize)
      throw std::invalid_argument(
          "Storage size does not match the logical layout");
    Usm storage(storageSize, shared);
    storage.shape.assign(logicalShape.begin(), logicalShape.end());
    storage.strides.assign(logicalStrides.begin(), logicalStrides.end());
    storage.copyFrom(array.data(), storageSize);
    *this = std::move(storage);
  }

  // Non-copyable
  Usm(const Usm &) = delete;
  Usm &operator=(const Usm &) = delete;
  // Movable
  Usm(Usm &&other) noexcept
      : ptr(std::exchange(other.ptr, nullptr)),
        size(std::exchange(other.size, 0)), shape(std::move(other.shape)),
        strides(std::move(other.strides)) {}
  Usm &operator=(Usm &&other) noexcept {
    if (this != &other) {
      release();
      ptr = std::exchange(other.ptr, nullptr);
      size = std::exchange(other.size, 0);
      shape = std::move(other.shape);
      strides = std::move(other.strides);
    }
    return *this;
  }

  void to(const nb::object &tensor) const {
    auto tensorSize = ::tensorSize(tensor);
    if (tensorSize != size) {
      throw std::invalid_argument("Tensor size does not match USM size!");
    }
    if (isArray(tensor)) {
      copyTo(nb::cast<HostArray>(tensor).data(), size);
      return;
    }
    auto cpu = tensor.attr("cpu")().attr("contiguous")();
    size_t cpuAddr = nb::cast<size_t>(cpu.attr("data_ptr")());
    copyTo(reinterpret_cast<void *>(cpuAddr), size);
    tensor.attr("copy_")(cpu);
  }

  void copyFrom(const void *src, size_t size) const {
    auto runtime = getRuntime();
    auto *event = runtime->memcpy(src, ptr, size, nullptr, 0);
    if (event) runtime->wait(&event, 1);
  }

  void copyTo(void *dst, size_t size) const {
    auto runtime = getRuntime();
    auto *event = runtime->memcpy(ptr, dst, size, nullptr, 0);
    if (event) runtime->wait(&event, 1);
  }

  unsigned rank() const { return shape.size(); }

  ~Usm() { release(); }

private:
  void setLayout(const nb::object &tensor) {
    auto rank = nb::cast<unsigned>(tensor.attr("dim")());
    shape.reserve(rank);
    strides.reserve(rank);
    auto shapeSize = tensor.attr("size");
    auto strideSize = tensor.attr("stride");
    for (unsigned i = 0; i < rank; ++i) {
      shape.push_back(nb::cast<int64_t>(shapeSize(i)));
      strides.push_back(nb::cast<int64_t>(strideSize(i)));
    }
  }

  void release() {
    if (ptr) getRuntime()->free(ptr);
    ptr = nullptr;
    size = 0;
  }
};

struct GpuModule {
  GpuModule(FutureProgram &&prog) : prog(std::move(prog)) {}

  Program *program() const { return prog.get().get(); }

private:
  FutureProgram prog;
};

NB_MODULE(graph_compiler, m) {
  m.doc() = "Graph Compiler";

  m.def(
      "ualloc",
      [](size_t size, bool shared = false) { return Usm(size, shared); },
      nb::arg("size"), nb::arg("shared") = false,
      "Allocate USM memory of the given size.");

  nb::class_<GpuModule>(m, "GpuModule")
      .def(nb::new_([](nb::str mlir, bool dump = false) {
             (void)dump;
             GpuCompiler::Options opts;
             opts.wait = true;
             opts.dump = dump;
             auto src = mlir.c_str();
             nb::gil_scoped_release release;
             return GpuModule{
                 GpuCompiler::get().compile<ZeGpuRuntime>(src, opts)};
           }),
           nb::arg("mod"), nb::arg("dump") = false)

      .def("__call__", [](GpuModule &mod, nb::args args) {
        llvm::SmallVector<std::unique_ptr<Usm>> tensorUsms;
        llvm::SmallVector<nb::object> tensors;
        llvm::SmallVector<nb::object> cpus;
        SmallBuilder<> builder;
        nb::object device; // Set if any tensor is accessed in place

        for (size_t i = 0; i < args.size(); ++i) {
          nb::object arg = args[i];
          // A Python int is an index or i64 scalar argument.
          if (nb::isinstance<nb::int_>(arg)) {
            builder.store(ArgStorage(nb::cast<int64_t>(arg)));
            continue;
          }
          // Avoid copy if the tensor is already on the device and contiguous
          if (isTensor(arg) && nb::cast<bool>(arg.attr("is_contiguous")())) {
            auto addr = nb::cast<uintptr_t>(arg.attr("data_ptr")());
            auto *ptr = reinterpret_cast<void *>(addr);
            // 2D block load/store requires a 64-byte aligned base address
            if (addr % 64 == 0 && getRuntime()->isDevicePtr(ptr)) {
              auto dim = [&](const char *name) {
                return [&arg, name](unsigned axis) {
                  return nb::cast<int64_t>(arg.attr(name)(axis));
                };
              };
              builder.storeMemref(ptr, nb::cast<unsigned>(arg.attr("dim")()),
                                  dim("size"), dim("stride"));
              device = arg.attr("device");
              continue;
            }
          }
          Usm *usm;
          if (isArray(arg) || isTensor(arg)) {
            nb::object cpu =
                isArray(arg) ? arg : arg.attr("cpu")().attr("contiguous")();
            tensorUsms.emplace_back(std::make_unique<Usm>(cpu));
            usm = tensorUsms.back().get();
            tensors.push_back(std::move(arg));
            cpus.push_back(std::move(cpu));
          } else {
            usm = &nb::cast<Usm &>(arg);
          }
          builder.storeMemref(usm->ptr, usm->rank(), usm->shape.data(),
                              usm->strides.data());
        }

        // PyTorch may still be writing the tensors in its own queue.
        if (device.is_valid())
          nb::module_::import_("torch").attr("xpu").attr("synchronize")(device);

        {
          nb::gil_scoped_release release;
          auto program = mod.program();
          auto runtime = getRuntime();
          program->main(builder.build(*program), runtime);
        }

        for (size_t i = 0; i < tensors.size(); ++i) {
          tensorUsms[i]->to(cpus[i]);
          if (isTensor(tensors[i])) tensors[i].attr("copy_")(cpus[i]);
        }
      });

  nb::class_<Usm>(m, "Usm")
      .def(nb::init<size_t, bool>(), nb::arg("size"), nb::arg("shared") = false,
           "Allocate USM memory of the given size.")
      .def(nb::init<nb::object, bool>(), nb::arg("tensor"),
           nb::arg("shared") = false,
           "Allocate USM memory and copy the data from tensor.")
      .def(nb::init<nb::object, const std::vector<int64_t> &,
                    const std::vector<int64_t> &, unsigned, bool>(),
           nb::arg("tensor"), nb::arg("shape"), nb::arg("strides"),
           nb::arg("element_bits"), nb::arg("shared") = false,
           "Copy storage with an explicit logical shape and element strides.")
      .def("to", &Usm::to, nb::arg("tensor"),
           "Copy the data from USM to the given tensor.");

  nb::class_<Profiler>(m, "GpuRuntimeProfiler")
      .def_static(
          "get", &Profiler::get, nb::rv_policy::reference,
          "Return the profiler of the current thread or None if profiling "
          "is disabled. Must be used on this thread only.")
      .def_prop_ro(
          "active", [](const Profiler &p) { return p.events.has_value(); },
          "Whether a session is active on the current thread.")
      .def("start", &Profiler::start, nb::call_guard<nb::gil_scoped_release>(),
           "Start a session on the current thread and return the start time.")
      .def("stop", &Profiler::stop, nb::call_guard<nb::gil_scoped_release>(),
           "Stop the session and return the end time and the list of "
           "(kind, name, begin, end) events.")
      .def(
          "flush_cache", [](Profiler &p) { p.impl->flushCache(); },
          nb::call_guard<nb::gil_scoped_release>(),
          "Evict the device cache. Call it after stop().");
}
