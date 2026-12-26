// nvcc: warning only; never called from a kernel
double host_only(double x);
template <typename T> __host__ __device__ T through(const T x) { return host_only(x); }
double on_host(const double x) { return through(x); }
__global__ void kernel(double* const v) { v[threadIdx.x] = 1.0; }
