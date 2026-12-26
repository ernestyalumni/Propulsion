// nvcc: reject (guide 13.0.2, 18.5.22.5)
struct Table { static constexpr double coefficients[3] {1.0, 2.0, 3.0}; };
__global__ void kernel(double* const v) { v[threadIdx.x] = Table::coefficients[threadIdx.x % 3]; }
