// nvcc: reject (guide 13.0.2, 18.5.22.5: not of scalar type)
struct Gas { double molar_mass; double heat_capacity_ratio; };
inline constexpr Gas air {0.0289644, 1.4};
__global__ void kernel(double* const v) { v[threadIdx.x] *= air.molar_mass; }
