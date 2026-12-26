// Error in nvcc: a private member type is a template argument of a kernel
// (guide 18.5.12).
#include <cuda_runtime.h>
template <class T> __global__ void kernel(double* y) { y[0] = sizeof(T); }
class Vehicle
{
  struct State { double x; };
  public:
    static void run(double* y) { kernel<State><<<1, 1>>>(y); }
};
void run(double* y) { Vehicle::run(y); }
