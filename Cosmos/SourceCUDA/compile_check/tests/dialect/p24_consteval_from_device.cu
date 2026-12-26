// nvcc: accept (guide 13.0.2, 18.5.25.4)
consteval double ten() { return 10.0; }
__global__ void kernel(double* const v) { v[threadIdx.x] = ten(); }
