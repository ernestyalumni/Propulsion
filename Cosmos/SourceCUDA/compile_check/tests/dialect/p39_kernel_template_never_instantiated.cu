// nvcc: accept, and compile nothing; the check must not call that a pass
template <typename T> __global__ void kernel(T* const v) { v[threadIdx.x] = T {}; }
