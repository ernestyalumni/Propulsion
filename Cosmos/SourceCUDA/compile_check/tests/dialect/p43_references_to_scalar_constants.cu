// Error in nvcc, six times: device code takes the address of a scalar constexpr
// host variable or binds a reference to it (guide 18.5.14, 18.5.22.5).
#include "Utilities/HostDevice.h"
#include <cuda_runtime.h>
inline constexpr double kScale {2.5};
struct View { const double& value; };
struct Holder
{
  const double& value;
  COSMOS_HOST_DEVICE Holder(): value {kScale} {}
};
COSMOS_HOST_DEVICE double read(const double& x) { return x; }
COSMOS_HOST_DEVICE const double& give() { return kScale; }
__global__ void bind(double* y)
{
  const double* const address {&kScale};
  const double& reference {kScale};
  const View view {kScale};
  y[0] = *address + reference + view.value + read(kScale) + give() +
    Holder{}.value;
}
