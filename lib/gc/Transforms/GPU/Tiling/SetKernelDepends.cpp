//===------ SetKernelDepends.cpp - Set GPU kernel deps ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gc/Utils/Transform.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::gc;

namespace mlir::gc {
#define GEN_PASS_DECL_SETKERNELDEPENDS
#define GEN_PASS_DEF_SETKERNELDEPENDS
#include "gc/Transforms/Passes.h.inc"
} // namespace mlir::gc

namespace {

struct SetKernelDepends final
    : ::mlir::gc::impl::SetKernelDependsBase<SetKernelDepends> {
  void runOnOperation() override {
    getOperation().walk([&](scf::ForallOp forallOp) {
      auto kernelName = dyn_cast_if_present<StringAttr>(
          forallOp->getAttr(GC_ATTR_KERNEL_NAME));
      if (!kernelName) return WalkResult::skip();

      SmallVector<Value> pending(forallOp.getResults());
      llvm::SmallPtrSet<Operation *, 16> visited;
      while (!pending.empty()) {
        auto value = pending.pop_back_val();
        for (auto user : value.getUsers()) {
          if (!visited.insert(user).second) continue;
          auto kernel = getKernelLoop(user);
          if (!kernel) {
            llvm::append_range(pending, user->getResults());
            continue;
          }
          if (kernel == forallOp) continue;
          KernelAttrs attrs(kernel, getAttrValue<StringRef>(
                                        kernel->getAttr(GC_ATTR_KERNEL_NAME)));
          SmallVector<StringRef> depends =
              attrs.getDepends().value_or(SmallVector<StringRef>());
          if (std::find(depends.begin(), depends.end(),
                        kernelName.getValue()) == depends.end()) {
            depends.push_back(kernelName.getValue());
            attrs.setDepends(depends);
          }
        }
      }

      return WalkResult::skip();
    });
  }
};

} // namespace
