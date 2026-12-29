//===- PipelineBuilder.h - Pipeline phases and IR dumps ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_BACKEND_PIPELINEBUILDER_H
#define GC_BACKEND_PIPELINEBUILDER_H

#include <algorithm>
#include <memory>
#include <string>

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include "gc/Transforms/Passes.h"
#include "gc/Utils/Misc.h"

namespace mlir::gc {

struct TruncatingPrintIRPass
    : PassWrapper<TruncatingPrintIRPass, OperationPass<>> {
  std::string label;
  llvm::raw_ostream &stream;
  bool truncate;
  TruncatingPrintIRPass(StringRef label, llvm::raw_ostream &stream,
                        bool truncate)
      : label(label.str()), stream(stream), truncate(truncate) {}
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TruncatingPrintIRPass)

  void runOnOperation() override {
    stream << "// -----// IR Dump " << label << " //----- //\n";

    if (truncate) {
      std::string buf;
      llvm::raw_string_ostream os(buf);
      getOperation()->print(os);

      constexpr size_t kKeep = 32;
      auto tr = [&](StringRef marker, bool closeParen) {
        std::string result;
        size_t pos = 0;
        while (pos < buf.size()) {
          size_t found = buf.find(marker, pos);
          if (found == std::string::npos) {
            result += buf.substr(pos);
            buf = result;
            return;
          }
          result += buf.substr(pos, found - pos);
          size_t start = found + marker.size();
          size_t end = buf.find('"', start);
          size_t len = end - start;
          result += marker;
          result += buf.substr(start, std::min(len, kKeep));
          if (len > kKeep)
            result += "...<" + std::to_string(len) + " chars>...";
          result += '"';
          if (closeParen) result += ')';
          pos = end + (closeParen ? 2 : 1); // skip closing `"` [and `)`]
        }
        buf = result;
      };
      tr("bin = \"", false);
      tr("_SPIRV(\"", true);
      tr("_Bin(\"", true);
      stream << buf << "\n";
    } else {
      getOperation()->print(stream);
    }

    markAllAnalysesPreserved();
  }
};

// Adds the passes to pm, optionally dumping the IR between them.
struct PipelineBuilder {
  OpPassManager &pm;
  // Truncate the binary blobs in the subsequent dumps. There are no blobs until
  // the kernels are serialized.
  bool truncate = false;

  PipelineBuilder(OpPassManager &pm, const GPUPipelineOptions &opts) : pm(pm) {
    static bool dumpIr = gcGetEnv("GC_DUMP_IR", false);
    if (opts.dump || dumpIr)
      stream = opts.dumpStream ? opts.dumpStream : &llvm::dbgs();
  }

  // Dumps the IR, if dumping is enabled.
  void dump(StringRef name) {
    if (stream)
      pm.addPass(
          std::make_unique<TruncatingPrintIRPass>(name, *stream, truncate));
  }

  // Adds the passes of the phase, followed by a cleanup and a dump.
  void phase(StringRef name, llvm::function_ref<void()> addPasses) {
    addPasses();
    pm.addPass(createCSEPass());
    pm.addPass(createCanonicalizerPass());
    dump(name);
  }

private:
  llvm::raw_ostream *stream = nullptr;
};
} // namespace mlir::gc

#endif // GC_BACKEND_PIPELINEBUILDER_H
