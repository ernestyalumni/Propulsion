// Error in nvcc: a static member function cannot be __global__ (guide 18.5.11.2).
#include <cuda_runtime.h>
struct Batch { static __global__ void kernel(double* y) { y[0] = 1.0; } };
void run(double* y) { Batch::kernel<<<1, 1>>>(y); }
