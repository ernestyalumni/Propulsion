// nvcc: reject (guide 13.0.2, 18.5.10.3: no pass-by-reference)
struct Parameters { double a; };
__global__ void kernel(double* const v, const Parameters& p) { v[threadIdx.x] = p.a; }
