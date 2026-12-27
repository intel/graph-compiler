// RUN: not gc-opt %s --gc-gpu-pipeline=target=foo 2>&1 | FileCheck %s

// CHECK: Unknown target 'foo'. Available targets: {{[a-z]+}}
func.func @main() {
  return
}
