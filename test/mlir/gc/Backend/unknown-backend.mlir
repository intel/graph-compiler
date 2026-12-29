// RUN: not gc-opt %s --gc-gpu-pipeline=backend=foo 2>&1 | FileCheck %s

// CHECK: Unknown backend 'foo'. Available backends: {{[a-z]+}}
func.func @main() {
  return
}
