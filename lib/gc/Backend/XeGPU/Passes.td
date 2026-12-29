//===- Passes.td - XeGPU backend passes -----------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_BACKEND_XEGPU_PASSES
#define GC_BACKEND_XEGPU_PASSES

include "mlir/Pass/PassBase.td"

def GpuDeviceProps : Pass<"gpu-dev-props", "ModuleOp"> {
  let summary = "Set GPU device properties.";
  let description = [{
    Set module wide GPU device attributes.
  }];
  let options = [
    Option<"arch", "arch", "std::string",
           /*default=*/"\"bmg\"", "GPU architecture.">,
    Option<"maxWgSize", "max-wg-size", "size_t",
           /*default=*/"1024", "Maximum workgroup size.">,
    ListOption<"sgSizes", "sg-sizes", "size_t",
               "Subgroup sizes supported by the device.">
    ];
}

//===----------------------------------------------------------------------===//
// Tiling (lib/gc/Backend/XeGPU/Tiling)
//===----------------------------------------------------------------------===//

def TileContraction : Pass<"tile-contract", "func::FuncOp"> {
  let summary = "Tile contraction operations.";
  let description = [{
    Tile contraction operations and fuse their producers.
    Respect the block-load widths of narrow inputs traced through elementwise
    producers and slices, using their physical contiguous dimensions.
    Producer fusion requires projected-permutation result maps, but allows
    non-projected input maps.
  }];
}

def TileGroupedMatmul : Pass<"tile-grouped-matmul", "func::FuncOp"> {
  let summary = "Tile grouped matmul operations.";
  let description = [{
    Tile 'linalgx.grouped_matmul' ops (work-group level) and the contractions
    they decompose into (sub-group level). Must run after 'tile-contract'.
    Respect the shared narrow-input block-load constraints. Inputs contiguous
    along K and the group offsets do not constrain the N split.
    Fuse producers into sub-group reduction loops through rank-reducing
    work-group slices.
  }];
}

def TileAttention : Pass<"tile-attention", "func::FuncOp"> {
  let summary = "Tile attention operations.";
  let description = [{
    Tile 'linalgx.attention' ops.
  }];
}

def TileParallel : Pass<"tile-parallel", "func::FuncOp"> {
  let summary = "Tile parallel operations.";
  let description = [{
    Tile parallel operations and fuse their producers.
  }];
}

//===----------------------------------------------------------------------===//
// Kernels (lib/gc/Backend/XeGPU)
//===----------------------------------------------------------------------===//

def GpuKernelOutline : Pass<"gpu-kernel-outline", "ModuleOp"> {
  let summary = "Outline GPU kernels.";
  let description = [{
    Convert scf.forall operations into GPU kernels and attach the xevm target
    to the outlined kernel modules. The target chip is taken from the device
    attributes, see the GpuDeviceProps pass.
  }];
  let dependentDialects = ["scf::SCFDialect", "gpu::GPUDialect", "xevm::XeVMDialect"];
  let options = [
    Option<"cmdOptions", "cmd-options", "std::string",
           /*default=*/[{""}],
           "Command line options to pass to the downstream compiler. These are "
           "stored as the flags of the xevm target.">
    ];
}

def SetGpuFastMath : Pass<"set-gpu-fast-math"> {
  let summary = "Set fastmath attribute on math.exp ops in GPU modules.";
  let description = [{
    Walks GPU modules and sets the fastmath=fast attribute on all math.exp
    operations.
  }];
}

def SetLayouts : Pass<"set-layouts"> {
  let summary = "Set XeGPU layouts.";
  let description = [{
    Sets layout attributes on anchor xegpu.* ops.
  }];
}

//===----------------------------------------------------------------------===//
// Attention optimizations (lib/gc/Backend/XeGPU/Attention)
//===----------------------------------------------------------------------===//

def HoistAttentionVLoad : Pass<"hoist-attention-v-load"> {
  let summary = "Hoist V-load to the beginning of flash-attention loop.";
  let description = [{
    Experimental pass that matches flash-attention patterns at the XeGPU level
    and moves the V-load (xegpu.load_nd before the second xegpu.dpas) to right
    after the K-load at the beginning of the scf.for loop.
  }];
}

def SetAttentionPrefetch : Pass<"set-attention-prefetch"> {
  let summary = "Set XeGPU prefetches on attention-pattern dpas and store ops.";
  let description = [{
    Walks the module to find scf.for loops containing
    at least two xegpu.dpas ops, and sets prefetch attributes on those dpas ops
    and on any downstream xegpu.store_nd ops.
  }];
}

def SetAttentionLayouts : Pass<"set-attention-layouts"> {
  let summary = "Set XeGPU layouts on attention-pattern dpas and store ops.";
  let description = [{
    Walks the module to find scf.for loops containing
    at least two xegpu.dpas ops, and sets layout attributes on those dpas ops
    and on any downstream xegpu.store_nd ops.
  }];
}

#endif // GC_BACKEND_XEGPU_PASSES
