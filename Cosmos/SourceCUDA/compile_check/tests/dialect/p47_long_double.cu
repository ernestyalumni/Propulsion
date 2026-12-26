// Not supported by nvcc in device code (guide 18.5.15).
#include "Utilities/HostDevice.h"
#include <cuda_runtime.h>
template <class F> COSMOS_HOST_DEVICE F half_turn() { return F(3.14159265358979323846L); }
__global__ void kernel(double* y) { y[0] = half_turn<double>(); }
