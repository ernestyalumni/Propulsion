// nvcc: reject, same signature (LLVM CompileCudaWithLLVM, overloading section)
__host__ double side() { return 0.0; }
__device__ double side() { return 1.0; }
__global__ void kernel(double* const v) { v[threadIdx.x] = side(); }
