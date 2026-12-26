// nvcc: accept, the table is used on the host only
inline constexpr double coefficients[3] {1.0, 2.0, 3.0};
template <int N> struct Buffer { double entries[N]; };
double on_host(const int i) { return coefficients[i]; }
__global__ void kernel(double* const v)
{
  Buffer<sizeof(coefficients) / sizeof(double)> buffer {{v[0], v[1], v[2]}};
  v[threadIdx.x] = buffer.entries[threadIdx.x % 3];
}
