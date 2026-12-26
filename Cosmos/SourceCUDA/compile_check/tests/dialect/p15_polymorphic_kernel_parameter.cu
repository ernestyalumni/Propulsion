// nvcc: not allowed (guide 13.0.2, 18.5.11.3)
struct Shape { double a; __host__ __device__ virtual double area() const { return a; } };
__global__ void kernel(double* const v, const Shape s) { v[threadIdx.x] = s.area(); }
