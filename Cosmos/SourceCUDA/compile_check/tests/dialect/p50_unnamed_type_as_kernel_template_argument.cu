// Error in nvcc: an unnamed type is a template argument of a kernel
// (guide 18.5.12).
#include <cuda_runtime.h>
enum { kPhases = 3 };
template <class T> __global__ void kernel(double* y) { y[0] = sizeof(T); }
void run(double* y) { kernel<decltype(kPhases)><<<1, 1>>>(y); }
