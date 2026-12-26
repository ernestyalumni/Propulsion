// Allowed as template arguments of a kernel: named types at namespace scope, in
// an unnamed namespace, as public members, and a struct named by its typedef
// (guide 18.5.12 forbids only local, private, protected and unnamed types).
#include <cuda_runtime.h>
struct Planet { double mu; struct Rotation { double rate; }; enum class Kind { rock, gas }; };
namespace { struct Wind { double speed; }; }
typedef struct { double x; } Legacy;
template <class T> __global__ void kernel(T value, double* y) { y[0] = sizeof(value); }
void run(double* y)
{
  kernel<<<1, 1>>>(Planet {1.0}, y);
  kernel<<<1, 1>>>(Planet::Rotation {1.0}, y);
  kernel<<<1, 1>>>(Planet::Kind::gas, y);
  kernel<<<1, 1>>>(Wind {1.0}, y);
  kernel<<<1, 1>>>(Legacy {1.0}, y);
  kernel<<<1, 1>>>(2.0f, y);
}
