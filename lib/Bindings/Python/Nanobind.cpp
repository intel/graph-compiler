//===-- Nanobind.cpp - Python bindings ------------------------*- C++ -*-===--//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/MathExtras.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "gc/GpuCompiler.h"
#include "gc/Runtime/ZeGpuRuntime.h"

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

  Program *program() {
    if (std::holds_alternative<FutureProgram>(prog)) {
      std::shared_ptr<Program> p = std::get<FutureProgram>(prog).get();
      prog = p;
    }
    auto *p = std::get<std::shared_ptr<Program>>(prog).get();
    if (!p) throw std::runtime_error("GPU module compilation failed");
    return p;
  }

private:
  std::variant<FutureProgram, std::shared_ptr<Program>> prog;
};

NB_MODULE(graph_compiler, m) {
  m.doc() = "Graph Compiler";

  m.def(
      "ualloc",
      [](size_t size, bool shared = false) { return Usm(size, shared); },
      nb::arg("size"), nb::arg("shared") = false,
      "Allocate USM memory of the given size.");

  m.def(
      "set_profiling", [](bool enable) { getRuntime()->setProfiling(enable); },
      nb::arg("enable"),
      "Enable or disable the kernel execution time profiling with the L0 "
      "kernel timestamps.");
  m.def(
      "is_profiling", [] { return getRuntime()->isProfiling(); },
      "Whether the kernel profiling is enabled.");
  m.def(
      "take_kernel_times",
      [] {
        nb::list result;
        for (auto &t : getRuntime()->takeKernelTimes())
          result.append(nb::make_tuple(t.kernel, t.ns));
        return result;
      },
      "Return and clear the (kernel name, execution time in ns) pairs of the "
      "kernels, completed while the profiling was enabled.");

  nb::class_<GpuModule>(m, "GpuModule")
      .def(nb::new_([](nb::str mlir, bool dump = false) {
             (void)dump;
             GpuCompiler::Options opts;
             opts.wait = true;
             opts.dump = dump;
             return GpuModule{
                 GpuCompiler::get().compile<ZeGpuRuntime>(mlir.c_str(), opts)};
           }),
           nb::arg("mod"), nb::arg("dump") = false)

      .def("__call__", [](GpuModule &mod, nb::args args) {
        llvm::SmallVector<std::unique_ptr<Usm>> tensorUsms;
        llvm::SmallVector<nb::object> tensors;
        llvm::SmallVector<nb::object> cpus;
        SmallBuilder<> builder;

        for (size_t i = 0; i < args.size(); ++i) {
          nb::object arg = args[i];
          // A Python int is passed as an index (i64) scalar argument.
          if (nb::isinstance<nb::int_>(arg)) {
            builder.store(ArgStorage(nb::cast<int64_t>(arg)));
            continue;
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
}
