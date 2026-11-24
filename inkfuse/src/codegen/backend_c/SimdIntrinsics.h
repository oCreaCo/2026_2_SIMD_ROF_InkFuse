// Term project, Step 2b: precompiled into /tmp/inkfuse_simd_intrinsics.pch by the inkfuse_install_runtime target.
// JIT fragments with explicit SIMD loops include <immintrin.h>; with the PCH, the include costs nothing.
#include <immintrin.h>
