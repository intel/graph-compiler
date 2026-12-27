// RUN: not gc-opt %s --gc-gpu-pipeline='target=generic-spirv target-opts={foo=1}' 2>&1 | FileCheck %s

// CHECK: no such option foo
func.func @main() {
  return
}
