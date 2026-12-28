#include "kernel2.h"

// Macros below are only in device
// These buffers can exceed the constant buffer limit on OpenCL 1.2 devices.
#if __OPENCL_C_VERSION__ < 200
#define PV_READ_ONLY __global const
#else
#define PV_READ_ONLY __constant
#endif
