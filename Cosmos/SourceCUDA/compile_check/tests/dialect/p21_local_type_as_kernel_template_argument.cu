// nvcc: reject (guide 13.0.2, 18.5.12)
template <typename T> __global__ void kernel(T* const v) { v[threadIdx.x] = T {}; }
void launch(void* const p) { struct Local { double x; }; kernel<<<1, 32>>>(static_cast<Local*>(p)); }
