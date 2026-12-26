// nvcc: ptxas stops on the unresolved symbol in whole-program mode
__device__ double defined_elsewhere(double x);
__global__ void kernel(double* const v) { v[threadIdx.x] = defined_elsewhere(v[threadIdx.x]); }
