// nvcc: needs --extended-lambda (guide 13.0.2, 18.7)
template <typename F>
__global__ void apply(double* const v, const F f) { v[threadIdx.x] = f(v[threadIdx.x]); }
void launch(double* const v, const double a)
{
  apply<<<1, 32>>>(v, [=] __device__ (const double x) { return a * x; });
}
