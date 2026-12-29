#!/usr/bin/env bash
# Match the compilation units in lib/main_procedure_cl.cpp. No device or OpenCL driver required.
set -euo pipefail
cd pocketvina/OpenCL/src/kernels
check_kernel() {
    for version in CL1.2 CL3.0; do
        for source in code_head.cl "$@"; do
            cat "$source"
            printf '\n'
        done | clang -x cl -target spir64 -cl-std="$version" -DSMALL_BOX -I../../inc \
            -cl-single-precision-constant -cl-unsafe-math-optimizations -cl-mad-enable -fsyntax-only -
    done
}
check_kernel kernel1.cl
check_kernel mutate_conf.cl matrix.cl visited.cl quasi_newton.cl kernel2.cl
