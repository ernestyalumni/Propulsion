// nvcc: reject (guide 13.0.2, 18.5.22.5), the table and its use are in a header
#include "host_table.h"
__global__ void kernel(double* const v) { v[threadIdx.x] = base_at(threadIdx.x % 3); }
