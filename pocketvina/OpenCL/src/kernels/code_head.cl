#include "kernel2.h"

// Macros below are only in device
// These buffers can exceed the constant buffer limit on OpenCL 1.2 devices.
#if __OPENCL_C_VERSION__ < 200
#define PV_READ_ONLY __global const
#else
#define PV_READ_ONLY __constant
#endif

// Keep the read-only atom and pair tables in the shared model. Only
// coordinates, forces and rigid transforms change during a search.
typedef struct {
    __global const m_cl* model;
    m_coords_cl m_coords;
    m_minus_forces minus_forces;
    rigid_cl rigid;
} search_state;
