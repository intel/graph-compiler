// REQUIRES: default-target-XeGPU
// RUN: gc-opt %s --gc-gpu-pipeline=dump=true -o /dev/null 2>&1 | FileCheck %s

// CHECK: IR Dump VectorToXegpu
func.func @main() {
  return
}
