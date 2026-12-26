// nvcc: reject (undefined in device code)
double gravity {9.80665};
__global__ void kernel(double* const v) { v[threadIdx.x] = gravity; }
