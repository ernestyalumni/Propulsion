//------------------------------------------------------------------------------
/// \file HostDevice.h
/// \brief One function, two targets: the host compiler and the CUDA compiler.
///
/// nvcc and clang both define __CUDACC__ while compiling a .cu file. A function
/// marked COSMOS_HOST_DEVICE is then compiled for the CPU and the GPU; in an
/// ordinary C++ build the mark is empty. So the physics a kernel runs is the
/// physics the GoogleTest suite and the golden vectors test on the CPU.
///
/// A marked function must not throw, allocate, or use the parts of the standard
/// library that exist only on the host. Validation that throws belongs in an
/// unmarked factory function that runs on the host.
//------------------------------------------------------------------------------
#ifndef UTILITIES_HOST_DEVICE_H
#define UTILITIES_HOST_DEVICE_H

#if defined(__CUDACC__)
#define COSMOS_HOST_DEVICE __host__ __device__
#else
#define COSMOS_HOST_DEVICE
#endif

#endif // UTILITIES_HOST_DEVICE_H
