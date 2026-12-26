// nvcc: reject (guide 13.0.2, 18.5.22.5), reached through a template
#include <concepts>
template <std::floating_point Field> struct Layers { static constexpr Field base[2] {0, 11000}; };
template <std::floating_point Field> __host__ __device__ Field base_of(const int i) { return Layers<Field>::base[i]; }
__global__ void kernel(double* const v) { v[threadIdx.x] = base_of<double>(threadIdx.x % 2); }
