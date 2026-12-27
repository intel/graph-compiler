// REQUIRES: default-target-GenericSPIRV
// RUN: gc-opt %s --gc-gpu-pipeline=dump=true -o /dev/null 2>&1 | FileCheck %s

// CHECK: IR Dump GpuToSPIRV
func.func @main() {
  return
}
