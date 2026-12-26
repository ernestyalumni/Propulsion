// nvcc: reject above 32,764 bytes (guide 13.0.2, 18.5.10.3)
struct Large { double a[4100]; };
__global__ void kernel(double* const v, const Large p) { v[threadIdx.x] = p.a[threadIdx.x]; }
