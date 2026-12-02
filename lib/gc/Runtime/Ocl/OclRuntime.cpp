// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "gc/Runtime/OclRuntime.h"
#include "gc/Utils/Error.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemAlloc.h"
#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace {
void check(cl_int status) {
  if (status != CL_SUCCESS) gcReportErr("OpenCL error: ", status);
}
} // namespace

namespace gc::gpu {
struct OclKernel {
  cl_program program;
  cl_kernel kernel;
  std::vector<ArgType> types;
  std::mutex mutex;
  ~OclKernel() {
    check(clReleaseKernel(kernel));
    check(clReleaseProgram(program));
  }
};

struct OclRuntime::Impl {
  cl_command_queue queue;
  cl_context context;
  cl_device_id device;
  DeviceInfo info;
  std::mutex allocationsMutex;
  std::unordered_set<Memory *> allocations;

  Memory *own(std::unique_ptr<Memory> memory) {
    std::lock_guard<std::mutex> lock(allocationsMutex);
    allocations.insert(memory.get());
    return memory.release();
  }

  ~Impl() {
    check(clFinish(queue));
    for (auto *memory : allocations) delete memory;
    check(clReleaseCommandQueue(queue));
  }
};

OclMemory::~OclMemory() {
  if (!owned) return;
  if (buffer) check(clReleaseMemObject(buffer));
  else llvm::deallocate_buffer(host, size, alignment);
}

OclRuntime::OclRuntime(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
OclRuntime::~OclRuntime() = default;

std::shared_ptr<OclRuntime> OclRuntime::create(cl_command_queue queue) {
  auto impl = std::make_unique<Impl>();
  check(clRetainCommandQueue(queue));
  impl->queue = queue;
  check(clGetCommandQueueInfo(queue, CL_QUEUE_CONTEXT, sizeof(impl->context),
                              &impl->context, nullptr));
  check(clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(impl->device),
                              &impl->device, nullptr));
  size_t size = 0;
  check(clGetDeviceInfo(impl->device, CL_DEVICE_NAME, 0, nullptr, &size));
  std::vector<char> name(size);
  check(clGetDeviceInfo(impl->device, CL_DEVICE_NAME, size, name.data(),
                        nullptr));
  impl->info.name = name.data();
  size_t maxGroup = 0;
  check(clGetDeviceInfo(impl->device, CL_DEVICE_MAX_WORK_GROUP_SIZE,
                        sizeof(maxGroup), &maxGroup, nullptr));
  impl->info.maxWgSize = maxGroup;
  return std::shared_ptr<OclRuntime>(new OclRuntime(std::move(impl)));
}

const DeviceInfo &OclRuntime::getDeviceInfo() const { return impl->info; }

OclRuntime::Kernel *OclRuntime::createKernel(const uint8_t *data, size_t size,
                                             const char *name, uint32_t nArgs,
                                             ArgType *argTypes) {
  cl_int status = CL_SUCCESS;
  cl_program program;
  uint32_t magic = 0;
  if (size >= sizeof(magic)) std::memcpy(&magic, data, sizeof(magic));
  bool source = llvm::StringRef(reinterpret_cast<const char *>(data), size)
                    .starts_with("// OpenCL C\n");
  if (source) {
    auto text = reinterpret_cast<const char *>(data);
    program =
        clCreateProgramWithSource(impl->context, 1, &text, &size, &status);
  } else if (magic == 0x07230203) {
#ifdef CL_VERSION_2_1
    program = clCreateProgramWithIL(impl->context, data, size, &status);
#else
    cl_platform_id platform;
    check(clGetDeviceInfo(impl->device, CL_DEVICE_PLATFORM, sizeof(platform),
                          &platform, nullptr));
    using CreateIL =
        cl_program(CL_API_CALL *)(cl_context, const void *, size_t, cl_int *);
    auto create =
        reinterpret_cast<CreateIL>(clGetExtensionFunctionAddressForPlatform(
            platform, "clCreateProgramWithILKHR"));
    if (!create) gcReportErr("OpenCL device does not support SPIR-V");
    program = create(impl->context, data, size, &status);
#endif
  } else {
    cl_int binaryStatus;
    program = clCreateProgramWithBinary(impl->context, 1, &impl->device, &size,
                                        &data, &binaryStatus, &status);
    check(status);
    check(binaryStatus);
  }
  check(status);
  status = clBuildProgram(program, 1, &impl->device,
                          source ? "-cl-std=CL1.2" : nullptr, nullptr, nullptr);
  if (status != CL_SUCCESS) {
    size_t length = 0;
    check(clGetProgramBuildInfo(program, impl->device, CL_PROGRAM_BUILD_LOG, 0,
                                nullptr, &length));
    std::vector<char> log(length + 1);
    check(clGetProgramBuildInfo(program, impl->device, CL_PROGRAM_BUILD_LOG,
                                length, log.data(), nullptr));
    gcReportErr("OpenCL program build failed: ", log.data());
  }
  auto kernel = clCreateKernel(program, name, &status);
  check(status);
  std::vector<ArgType> types;
  if (nArgs) types.assign(argTypes, argTypes + nArgs);
  return new Kernel{program, kernel, std::move(types), {}};
}

void OclRuntime::destroyKernel(Kernel *kernel) { delete kernel; }

OclRuntime::Event *OclRuntime::launch(Kernel *kernel, void **args,
                                      uint32_t nArgs, uint32_t gridX,
                                      uint32_t gridY, uint32_t gridZ,
                                      uint32_t blockX, uint32_t blockY,
                                      uint32_t blockZ, Event *const *deps,
                                      uint32_t nDeps) {
  if (!nDeps) deps = nullptr;
  if (nArgs != kernel->types.size())
    gcReportErr("OpenCL argument count mismatch");
  std::lock_guard<std::mutex> lock(kernel->mutex);
  for (uint32_t i = 0; i < nArgs; ++i) {
    auto type = kernel->types[i];
    if (type == ArgType::PTR) {
      auto *memory = *static_cast<Memory *const *>(args[i]);
      if (memory && !memory->buffer)
        gcReportErr("OpenCL kernel argument requires a device buffer");
      cl_mem buffer = memory ? memory->buffer : nullptr;
      check(clSetKernelArg(kernel->kernel, i, sizeof(buffer), &buffer));
    } else {
      check(clSetKernelArg(kernel->kernel, i, argSize(type), args[i]));
    }
  }
  size_t groups[] = {gridX, gridY, gridZ};
  size_t local[] = {blockX, blockY, blockZ};
  size_t global[] = {groups[0] * local[0], groups[1] * local[1],
                     groups[2] * local[2]};
  cl_event event;
  if (!global[0] || !global[1] || !global[2])
    check(clEnqueueMarkerWithWaitList(impl->queue, nDeps, deps, &event));
  else
    check(clEnqueueNDRangeKernel(impl->queue, kernel->kernel, 3, nullptr,
                                 global, local, nDeps, deps, &event));
  return event;
}

OclRuntime::Memory *OclRuntime::allocDevice(size_t size, size_t) {
  auto memory = std::make_unique<Memory>(cl_mem{});
  cl_int status;
  memory->buffer = clCreateBuffer(impl->context, CL_MEM_READ_WRITE,
                                  std::max<size_t>(size, 1), nullptr, &status);
  check(status);
  memory->owned = true;
  return impl->own(std::move(memory));
}

OclRuntime::Memory *OclRuntime::allocShared(size_t size, size_t alignment) {
  return allocDevice(size, alignment);
}

OclRuntime::Memory *OclRuntime::allocHost(size_t size, size_t alignment) {
  auto memory = std::make_unique<Memory>(static_cast<void *>(nullptr));
  memory->size = std::max<size_t>(size, 1);
  memory->alignment = alignment ? alignment : alignof(std::max_align_t);
  memory->host = llvm::allocate_buffer(memory->size, memory->alignment);
  memory->owned = true;
  return impl->own(std::move(memory));
}

void OclRuntime::free(Memory *ptr) {
  if (!ptr) return;
  {
    std::lock_guard<std::mutex> lock(impl->allocationsMutex);
    if (!impl->allocations.erase(ptr)) gcReportErr("Unknown OpenCL allocation");
  }
  delete ptr;
}

OclRuntime::Event *OclRuntime::memcpy(const Memory *src, Memory *dst,
                                      size_t size, Event *const *deps,
                                      uint32_t nDeps) {
  if (!nDeps) deps = nullptr;
  cl_event event;
  if (!size)
    check(clEnqueueMarkerWithWaitList(impl->queue, nDeps, deps, &event));
  else if (src->buffer && dst->buffer)
    check(clEnqueueCopyBuffer(impl->queue, src->buffer, dst->buffer, 0, 0, size,
                              nDeps, deps, &event));
  else if (dst->buffer)
    check(clEnqueueWriteBuffer(impl->queue, dst->buffer, CL_FALSE, 0, size,
                               src->host, nDeps, deps, &event));
  else if (src->buffer)
    check(clEnqueueReadBuffer(impl->queue, src->buffer, CL_FALSE, 0, size,
                              dst->host, nDeps, deps, &event));
  else {
    if (nDeps) check(clWaitForEvents(nDeps, deps));
    std::memcpy(dst->host, src->host, size);
    check(clEnqueueMarkerWithWaitList(impl->queue, 0, nullptr, &event));
  }
  return event;
}

OclRuntime::Event *OclRuntime::memcpyFromHost(const void *src, Memory *dst,
                                              size_t size, Event *const *deps,
                                              uint32_t nDeps) {
  OclMemory source(const_cast<void *>(src));
  return memcpy(&source, dst, size, deps, nDeps);
}

void OclRuntime::wait(Event *const *events, uint32_t nEvents) {
  if (nEvents) check(clWaitForEvents(nEvents, events));
  for (uint32_t i = 0; i < nEvents; ++i) check(clReleaseEvent(events[i]));
}
} // namespace gc::gpu
