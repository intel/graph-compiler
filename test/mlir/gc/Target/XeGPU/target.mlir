// RUN: gc-opt %s --gc-gpu-pipeline='target=xegpu dump=true' -o /dev/null 2>&1 | FileCheck %s

// CHECK: IR Dump VectorToXegpu
func.func @main() {
  return
}
