// nvcc: accept (guide 13.5, Table 43: concepts are supported in device code)
#include <concepts>
template <typename S> concept Scalable = requires(const S s) { { s.scale(2.0) } -> std::same_as<S>; };
struct Point { double x; __host__ __device__ Point scale(const double f) const { return Point {f * x}; } };
template <Scalable S> requires std::copyable<S>
__global__ void kernel(S* const v) { v[threadIdx.x] = v[threadIdx.x].scale(3.0); }
void launch(Point* const p) { kernel<<<1, 32>>>(p); }
