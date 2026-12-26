// nvcc: reject
#include <vector>
__global__ void kernel(double* const v) { std::vector<double> a(3); v[threadIdx.x] = a[0]; }
