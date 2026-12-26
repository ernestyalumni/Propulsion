#ifndef HOST_TABLE_H
#define HOST_TABLE_H
namespace Tables { inline constexpr double base[3] {1.0, 2.0, 3.0}; }
__host__ __device__ inline double base_at(const int i) { return Tables::base[i]; }
#endif
