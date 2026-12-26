// nvcc: undefined behaviour, diagnosed as a warning (guide 13.0.2, 10.1.4)
double host_only(double x);
template <typename T> __host__ __device__ T through(const T x) { return host_only(x); }
__global__ void kernel(double* const v) { v[threadIdx.x] = through(v[threadIdx.x]); }
