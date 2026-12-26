# Checking CUDA C++20 on this Mac, and what the GPU code needs

Written 2026-12-25; every web page was read on that day. Paths that start with
`$S` are in the toolchain directory that `setup/setup.sh <directory>` fills, with
`check_cuda.sh`, `setup/` and `tests/` copied beside it. Keep it outside git.

**State.** The approach works. `$S/check_cuda.sh` compiles a `.cu` file for an
RTX 3060 (`sm_86`) to PTX and for an x86-64 Linux host, as C++20. It also refuses
most of what clang accepts and NVIDIA's documentation says nvcc does not. **No
kernel has run, and nvcc, its assembler `ptxas` and g++ have never seen this
code.** Section 9 says how to close that gap.

## 1. How to use it

```bash
export COSMOS_SOURCE=<your worktree>/Cosmos/Source
$S/check_cuda.sh kernel.cu [extra compiler flags, for example -Werror]
```

| Step | What it does | It fails on |
|---|---|---|
| device | clang 23.1.5 to PTX, `-O3 -Wall -Wextra`, then a report on the PTX | any compile error; no kernel in the file; device memory allocation; recursion; an undefined device function; more than 32,764 bytes of kernel parameters |
| host | clang to an x86-64 Linux object, with the C++ library of g++ 13 | any compile error |
| rules | clang-tidy with `$S/setup/nvcc-rules.clang-tidy` | constructs clang accepts and nvcc's documentation forbids (section 3) |

Exit status: 0 passed, 1 failed, 2 could not start. One check takes 1 to 2 s.
The PTX and the object stay in the directory it prints.

- `CUDA_ARCH` selects another architecture, `CHECK_CUDA_OUT` the output
  directory.
- `CHECK_CUDA_RELAXED=1` is for a project that gives nvcc
  `--expt-relaxed-constexpr`. NVIDIA calls that option experimental and says its
  behaviour may change ([nvcc 4.2.3.25][n-relaxed]), so this library should not
  need it.
- `// NOLINT(custom-nvcc-...)` at the end of a line silences one rule there.
- A kernel template is compiled only if something launches it or instantiates it
  explicitly. The check fails on a file with no kernel in the PTX, so an
  uninstantiated template cannot pass unseen.

**Proof.** `$S/tests/run_controls.sh` runs files whose right verdict is known.
`fixed_size_kernel.cu` calls `hamilton_product` and `rotation_matrix` from
`FixedSize.h`: it passes, and the PTX holds the entry point `rotate_vectors`.
`host_only_call.cu` calls a host function from a kernel: it fails with "call to
`__host__` function from `__global__` function". The other files probe one
language rule each; all verdicts are as expected.

## 2. What a pass proves, and what it does not

It proves that the file is valid C++20 for clang's CUDA front end, that every
function a kernel reaches compiles for the GPU, and that none of the listed nvcc
restrictions is broken.

It does not prove that

- **nvcc accepts it.** nvcc parses with a different front end. The nvcc verdicts
  here come from its documentation and headers, not from running it.
- **it runs, or gives right numbers.** Nothing is assembled, linked or executed.
- **it fits the GPU.** Registers are assigned by `ptxas`; a launch can still
  fail for want of them (section 6).
- **g++ accepts the host part.** The host pass uses clang with g++'s library.

*Stricter than nvcc, on purpose.* Recursion and allocation are refused because
`Cosmos/VEHICLE_LIBRARY.md` forbids them. A host/device function that reaches a
host function is an error here; nvcc only warns unless told otherwise. A
constexpr host function is refused even in a constant expression: NVIDIA
documents that use as supported only with `--expt-relaxed-constexpr`
([guide 18.8][g-relaxed]). nvcc may accept some of it in practice; I could not
test that. A constexpr array read only by functions called in constant
expressions is allowed by nvcc and refused here.

*Not covered.* `thread_local` and C variable arguments in device code, more than
one parameter pack in a kernel template, kernel template arguments *built from*
local or private types, device use of an object with virtual functions that the
host constructed, and any limit of nvcc's front end that is not documented.

*A test against real nvcc code.* Another repository on this Mac has 70 `.cu`
files whose notes describe building and testing them on the RTX 3060 machine.
42 of them find all their headers here; 31 of these contain kernels, 134 in all.
The device pass and the rules accept all 42. The first run of that test exposed
three false alarms in my check, now fixed and kept as controls. The other 28
files need cuBLASLt, cuDNN, NVTX or helper headers that are not here.

## 3. Headers that clang and nvcc both accept

"clang" is clang 23 as shipped; "nvcc" is what NVIDIA documents for 13.0. Where
the two differ, the check sides with nvcc and refuses.

| In device code | clang | nvcc 13.0 | Write |
|---|---|---|---|
| calling a constexpr function that is not marked: `std::min`, `std::max`, `std::clamp`, `std::swap`, `std::array`'s `[]`, `std::numeric_limits<F>::epsilon()` | accepts | not supported ([18.5.22.4][g-constexpr-f]) | mark your own; a ternary, `std::fmin`, `std::fmax`; C arrays; constants as in the next row |
| **value** of a scalar `constexpr` variable at namespace scope or static member | accepts | allowed ([18.5.22.5][g-constexpr-v]) | `template <std::floating_point F> inline constexpr F machine_epsilon {std::numeric_limits<F>::epsilon()};` |
| the same scalar by reference or address | accepts | error ([18.5.22.5][g-constexpr-v]) | copy it to a local variable first |
| `constexpr` **array or class object** at namespace scope or static member | accepts | error ([18.5.22.5][g-constexpr-v]) | `static constexpr F table[] {...};` *inside* the marked function ([18.5.10.4][g-static]), or carry the table in the aggregate you pass (both in `p54_recommended_constants_and_tables.cu`) |
| two overloads that differ only in host or device | accepts | not possible ([LLVM][llvm]) | one function; `#if defined(__CUDA_ARCH__)` inside its body |
| a host/device function that reaches a host function | error | warning, undefined behaviour ([10.1.4][g-ub]) | mark it, or keep it on the host |
| `throw` reached from the device | error | not supported ([18.5.7][g-exceptions]) | validate in an unmarked factory |
| `long double`, also the literal `1.0L` | accepts | not supported ([18.5.15][g-long-double]) | `F(...)` of a double literal |
| `std::sin(n)` with an integer `n`, `std::isnormal`, `std::fpclassify` | accepts | no device overload (header `crt/math_functions.h`) | convert to `F` first |
| kernel parameter by reference, or of a class with virtual functions | accepts | error ([18.5.10.3][g-parameters], [18.5.11.3][g-virtual]) | aggregates by value |
| kernel template argument that is a local, private or unnamed type | accepts | error ([18.5.12][g-templates]) | a named type at namespace scope |
| lambda as a kernel argument | accepts | needs `--extended-lambda` ([18.7][g-lambda]) | a functor struct |
| kernel as a static member function, or `constexpr` | accepts | error ([18.5.11.2][g-members], [18.5.22.8][g-kernels]) | a free function |
| `<=>`, also defaulted | accepts | may need the relaxed option ([18.5.25.3][g-spaceship]) | compare members explicitly |
| concepts, `requires`, constrained kernel templates, `consteval` | accepts | supported since nvcc 12.0 ([18.4][g-cpp20], [18.5.25][g-cpp20-r]) | use them |
| `std::move`, `std::forward`, `std::initializer_list` | accepts | allowed by default ([18.5.22.2][g-initlist], [18.5.22.3][g-move]) | use them |

Three rules behind the table:

- **Two passes.** nvcc splits the file into host code and device code and
  compiles each; clang parses all of it in both passes ([LLVM][llvm]). Both
  define `__CUDACC__` and, in the device pass, `__CUDA_ARCH__`; only nvcc
  defines `__NVCC__`. The signature of a kernel, and the set of kernel templates
  that is instantiated, must not depend on `__CUDA_ARCH__`
  ([18.5.2.1][g-arch]).
- **Kernel arguments are copied as bytes**, and a destructor may run before the
  kernel ends ([18.5.10.3.1][g-arguments]). Put
  `static_assert(std::is_trivially_copyable_v<T>)` beside every type you pass.
- **`cuda::std::`** has working device versions of `array`, `complex`, `limits`,
  `swap` and the mathematics. NVIDIA recommends it over `std::`
  ([guide 13.5][g135-constexpr]). It needs the CUDA toolkit, so it cannot appear
  in headers that must also build as plain C++. CUDA 13.0 ships no
  `<cuda/std/algorithm>`.

## 4. Double-precision mathematics in device code

Write `std::sqrt(x)`, `std::exp(x)` and so on, with `<cmath>` included. For
`double` and for `float` these reach NVIDIA's device functions, and the same
line builds on the CPU. (Found by preprocessing the 13.0 headers with libstdc++
13, and compiled in `p36_math_functions_nvcc_has.cu`.) `std::hypot` with three
arguments, `std::lerp` and `std::clamp` do not exist on the device.

Largest error NVIDIA observed, in units in the last place, for `double`
([guide 17.1, Table 18][g-math]). NVIDIA derived these from "extensive but not
exhaustive tests", so they are not guaranteed bounds:

| ulp | Functions |
|---|---|
| 0 | `+ - * /`, `sqrt`, `fma`, `fmod`, `trunc`, `round`, `rint` |
| 1 | `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `cbrt`, `cosh`, `tanh` |
| 2 | `sin`, `cos`, `sincos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `atanh`, `pow`, `hypot`, `erf` |
| 3 | `asinh`, `acosh` |
| 5 | `erfc` |

- They set no `errno` and raise no floating-point exception
  ([guide 17][g-math-intro]). A domain error is a silent NaN: test the result.
- **CPU and GPU will not agree bit for bit.** nvcc fuses `a * b + c` into one
  rounding by default, for `double` too (`--fmad=true`,
  [nvcc 4.2.7.11][n-fmad]). Fusing alone, tried on this Mac's CPU with
  `rotation_matrix` and `matrix_vector_product` on 1,000,003 vectors, changed
  77 % of the results, by at most 2.6 times the double-precision epsilon
  relative to the vector's length. Compare with a tolerance, never for equality.
- Sine and cosine of one angle: `sincos` ([best practices 12.1.9][b-math]). It
  is not standard C++; `p53_sincos_on_both_sides.cu` has a wrapper that both
  sides accept.
- Small integer powers: multiply. `pow` is the most expensive function in the
  table of section 7.
- `-ftz`, `-prec-div` and `-prec-sqrt` change single precision only
  ([best practices 12.1.10][b-flags]). Avoid `-use_fast_math`.

## 5. One batch: memory, launch, errors

A complete program, compiled by the check but never run, is
`$S/tests/batch_project/batch_example.cu`. Its core:

```cpp
void require(const cudaError_t status, const char* const what)
{
  if (status != cudaSuccess)
  {
    throw std::runtime_error {std::string {what} + ": " +
      cudaGetErrorName(status) + ", " + cudaGetErrorString(status)};
  }
}

const int blocks {(count + threads_per_block - 1) / threads_per_block};
require(cudaGetLastError(), "before the launch");
body_to_inertial_batch<F><<<blocks, threads_per_block>>>(
  device_attitude.get(), device_body.get(), device_inertial.get(), count);
require(cudaGetLastError(), "launch of body_to_inertial_batch");
require(cudaDeviceSynchronize(), "run of body_to_inertial_batch");
```

- **Every runtime call returns an error code, except a launch.** Call
  `cudaGetLastError()` before it, to clear old errors, and directly after it,
  for errors of the launch itself. The kernel then still runs. What goes wrong
  while it runs is reported by a later call, so synchronise and check that
  ([guide 6.2.12][g-errors]).
- After an illegal address (700), a timeout (702) or a launch failure (719) the
  process cannot use CUDA again and must be restarted
  ([runtime API][r-types]). There is nothing to recover: report and stop.
- `cudaMalloc` does not clear the memory. `cudaFree(nullptr)` does nothing;
  freeing twice is an error ([runtime API][r-memory]). Let a
  `std::unique_ptr` with a `cudaFree` deleter own it.
- A copy to the host returns when it is complete. A copy from ordinary host
  memory to the device returns once the data is staged, so the host buffer may
  be reused ([synchronisation][r-sync]). A wrong `cudaMemcpyKind` is undefined
  behaviour ([runtime API][r-memory]).
- In the kernel, guard with `if (i < count)`: the last block is partly empty.
  Copy the state to a local variable, integrate, and store it once at the end.
- Long flights: 702 means that a kernel ran too long, which can happen only if
  the device has a time limit ([runtime API][r-types]). If the RTX 3060 also
  drives a display, fly in chunks of steps, one launch each.

## 6. Block size

NVIDIA's advice ([best practices 11.3][b-blocks]): a multiple of 32, the warp
size; 128 to 256 threads as a first range to try; more blocks than
multiprocessors, so that all are busy, and thousands of blocks per launch.

For a flight kernel with one vehicle per thread, no shared memory and no
barriers, start with **128** and measure. The reasons are the limits of compute
capability 8.6 ([guide 20.2, Table 27][g-limits]): a multiprocessor has 65,536
registers of 32 bits, at most 255 per thread, and runs at most 1,536 threads in
at most 16 blocks. A `double` takes two registers. So a kernel that uses 255
registers has room for about 257 threads. One block of 256 then only just fits,
and any rounding up when registers are allocated makes its launch fail; blocks
of 128 still run.

Ask the kernel instead of guessing. `cudaFuncGetAttributes` gives
`maxThreadsPerBlock`, `numRegs` and `localSizeBytes` ([runtime API][r-attr]);
the example prints them. Local memory above zero means some data does not live
in registers. A launch with too many threads for the registers fails with
`cudaErrorLaunchOutOfResources` (701). At compile time,
`nvcc --resource-usage` prints the same ([nvcc 4.2.8.16][n-usage]).

## 7. What double precision costs on the RTX 3060

NVIDIA states it for the GA102, the larger chip of the same family: two
double-precision units per multiprocessor, and a double-precision rate of
**1/64** of single precision ([whitepaper, page 10][w-ga102]). For all of
compute capability 8.6, the RTX 3060 included, the guide gives the same two
units next to 128 for single precision ([guide 20.7.1][g-8x]), and the best
practices guide 2 against 128 results per clock ([Table 5][b-rate]).

From the RTX 3060's 3,584 cores and 1.78 GHz boost clock
([product page][p-3060]) follow, by arithmetic and not by measurement:

- 3,584 / 128 = 28 multiprocessors.
- At most 28 x 2 x 1.78e9 = **1.0e11 double-precision instructions per second**,
  or 0.20 TFLOPS when each is a fused multiply-add. Single precision: 12.8
  TFLOPS.
- One double-precision instruction of a warp occupies those two units for 16
  clocks. A few warps keep them busy, so a double-precision kernel gains little
  from more threads per multiprocessor and can afford many registers.

Double-precision instructions in the PTX of one call (clang 23 with NVIDIA's
13.0 library; counted in the text, rare branches included; `ptxas` later expands
each division and square root into more):

| Call | Add, multiply, fuse | Divide or root |
|---|---|---|
| `exp` | 16 | 0 |
| `sincos` | 19 | 0 |
| `sin` and `cos` separately | 27 | 0 |
| `atan2` | 23 | 1 |
| `log` | 30 | 1 |
| `tanh` | 33 | 1 |
| `exp(1.4 * log(x))` | 47 | 1 |
| `pow(x, 1.4)` | 77 | 1 |

**Sizing a run.** One Runge-Kutta step of a torque-free rigid body in
`rigid_body_kernel.cu` is 169 such instructions, 16 divisions and one square
root. So the RTX 3060 can do at most 1.0e11 / 169 = 5.9e8 of these steps per
second, before the divisions and the root. Count your own kernel the same way,
in the PTX that the check leaves behind. Expect less than this ceiling.

What should help, judged from these counts and not measured: avoid `pow` in the
inner loop; divide once and multiply by the reciprocal; keep the state and the
integrator in double, and move to `float` only what a test shows to be
insensitive. Conversions between the two also run at 2 results per clock
([Table 5][b-rate]).

## 8. CMake

`$S/tests/batch_project/CMakeLists.txt` is a complete stand-alone project. The
settings that matter:

```cmake
cmake_minimum_required(VERSION 3.25.2)
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Compute capabilities, no dot")
project(cosmos_cuda LANGUAGES CXX CUDA)

target_compile_options(cosmos_headers INTERFACE
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-Wall,-Wextra>
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--Werror=cross-execution-space-call>
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--display-error-number>)

set_target_properties(batch_example PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
```

- **3.25.2** is the first CMake with C++20 for nvcc
  ([release notes][c-325]).
- `CUDA_STANDARD_REQUIRED ON`: without it CMake silently falls back to an older
  standard ([CUDA_STANDARD][c-standard]).
- `CMAKE_CUDA_ARCHITECTURES` must not be empty ([CUDA_ARCHITECTURES][c-arch]).
  Set it before `project()`, which already uses it to test the compiler.
- `--Werror=cross-execution-space-call` turns nvcc's warning about a host
  function reached from the device into an error ([nvcc 4.2.8.10][n-werror]).
  **This is the most important line**: it gives nvcc the strictness of the check.
- Leave `CUDA_SEPARABLE_COMPILATION` off. Header-only code does not need it
  ([property][c-rdc]).
- To choose the host compiler, pass `-DCMAKE_CUDA_HOST_COMPILER=g++-13` on the
  command line, not in the file ([variable][c-host]). nvcc 13.0 accepts GCC 6 to
  15 and clang 7 to 20, and C++20 needs GCC 10 or clang 11
  ([installation guide 2.3][i-host]).

Tested here with CMake 4.2.0 and a stand-in for nvcc that only records its
command line. For compiler version 13.0.88 CMake wrote
`-O3 -DNDEBUG -std=c++20 --generate-code=arch=compute_86,code=[compute_86,sm_86]`
and the three options above. Real nvcc has not seen the project. If g++ then
warns inside code that nvcc generated, drop the `-Xcompiler` line.

## 9. The better check: nvcc itself

**On the RTX 3060 machine.** The repository records driver 580.76, CUDA 13.0
without its update level, a GTX 980 Ti as `nvidia-smi` index 0 and the RTX 3060
as index 1. CUDA 13 cannot compile for the 980 Ti
([release notes 2.5.2][l-arch]), and CUDA numbers the faster GPU first unless
told otherwise ([environment][e-order]). So pin the GPU:

```bash
cmake -S . -B build -DCOSMOS_SOURCE=<worktree>/Cosmos/Source
cmake --build build
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  ctest --test-dir build --output-on-failure
```

Error 209, `cudaErrorNoKernelImageForDevice`, means the wrong GPU was used.

**On this Mac, once Docker is running.** NVIDIA publishes nvcc 13.0.88 for
arm64 Linux, so an Apple-silicon Mac needs no emulation for it. The image
`nvidia/cuda:13.0.2-devel-ubuntu24.04` has an arm64 version of 3.93 GB, updated
2025-11-05 ([Docker Hub][s-docker]). I did not run this, because Docker was not
running and I was not to start it:

```bash
docker run --rm -v <worktree>:/w:ro nvidia/cuda:13.0.2-devel-ubuntu24.04 \
  nvcc -std=c++20 -arch=sm_86 --Werror=cross-execution-space-call \
  --resource-usage -I/w/Cosmos/Source -c /w/<file>.cu -o /tmp/out.o
```

That would add nvcc's own front end, `ptxas` with its register counts, and g++.
It still runs no kernel. I recommend it as the next step: it removes most of
what section 2 lists as unproven.

## 10. The toolchain and its licences

Rebuild it with `$S/setup/setup.sh <directory>`. That downloads about 1 GB and
checks every file against the SHA-256 in the script. I tested it from the
archives already here, not with fresh downloads, and the controls pass in the
rebuilt copy. `check_cuda.sh`, `setup/` and `tests/` are our own text and are
kept in this directory.

| Part | From | Licence |
|---|---|---|
| clang, clang-tidy 23.1.5, macOS arm64, published 2026-11-03 | [LLVM release][s-llvm] | Apache-2.0 with LLVM exception |
| headers and `libdevice.10.bc` of CUDA 13.0.2, 2025-10-09: crt, cudart 13.0.96, nvcc and nvvm 13.0.88, cccl 13.0.85, curand 10.4.0.35 | [NVIDIA redistributables][s-nvidia] | CUDA Toolkit EULA, last updated 2025-01-12 |
| glibc 2.39, libstdc++ 13.3 and Linux 6.8 headers of Ubuntu 24.04 | [Ubuntu mirror][s-ubuntu] | LGPL-2.1, GPL-3 with the GCC runtime exception, GPL-2 with the syscall note |

NVIDIA's EULA allows installing and using the SDK. It forbids modifying it and
distributing it, apart from the libraries its Attachment A names; the headers
and the bitcode are not among them. So **none of the downloaded files may go
into the repository**, nor the generated PTX, which contains code of NVIDIA's
library. The headers I changed are clang's, not NVIDIA's. The licence texts are
in `cuda-13.0/licenses/`, `sysroot-ubuntu-24.04/licenses/` and
`llvm-23.1.5/include/llvm/Support/LICENSE.TXT`.

clang 23 supports CUDA up to 13.2 (`clang/Basic/Cuda.h`). In the list of LLVM
releases, 23.1.6 to 23.1.8 had no macOS archive.

## 11. Numbers and their sources

All official and read on 2026-12-25, except where the last column says derived or
measured.

| Quantity | As stated | SI | Source, date of the page | Confidence |
|---|---|---|---|---|
| RTX 3060 CUDA cores | 3584 | 3584 | [product page][p-3060], undated | official |
| Boost, base clock | 1.78, 1.32 GHz | 1.78e9, 1.32e9 Hz | [product page][p-3060], undated | official |
| Memory | 12 GB GDDR6, 192 bit (also sold: 8 GB, 128 bit) | 1.2e10 B | [product page][p-3060], undated | official |
| Double-precision rate, GA102 | 1/64 of FP32 | 1/64 | [GA102 whitepaper v2.1][w-ga102], p. 10, file of 2021-12 | official |
| FP32, FP64 cores per multiprocessor, 8.6 | 128, 2 | 128, 2 | [guide 20.7.1][g-8x], 2025-11-02 | official |
| `double` add, multiply, fuse, 8.6 | 2 results per clock and multiprocessor | 2 | [best practices, Table 5][b-rate], 2025-10-02 | official |
| Multiprocessors of the RTX 3060 | | 28 | 3584 / 128 | derived |
| Double-precision ceiling | | 1.0e11 instructions/s, 2.0e11 FLOP/s | 28 x 2 x 1.78e9 | derived, not measured |
| Single-precision ceiling | | 1.28e13 FLOP/s | 3584 x 2 x 1.78e9 | derived, not measured |
| Threads per block; warp | 1024; 32 | same | [guide, Table 27][g-limits], 2025-11-02 | official |
| Blocks, warps, threads per multiprocessor, 8.6 | 16, 48, 1536 | same | [guide, Table 27][g-limits] | official |
| Registers per multiprocessor; per thread | 64 K of 32 bit; 255 | 65,536 (262,144 B); 255 | [guide, Table 27][g-limits] | official |
| Kernel parameters | 32,764 bytes | 32,764 B | [guide 18.5.10.3][g-parameters], 2025-11-02 | official |
| Driver for CUDA 13.0.2 | >= 580.95.05 shipped; >= 580 for 13.x | | [release notes][l-notes], 2025-12-03 | official |
| Fused against unfused rotation | | 77 % differ, by up to 5.72e-16 relative | this Mac, Apple clang 17, 1,000,003 samples | measured |
| Instructions per function, per step | | section 7 | PTX from clang 23.1.5, `sm_86` | measured, static count |

## 12. Where sources disagree

- **macOS.** LLVM's page says macOS "is no longer supported for CUDA
  compilation" ([LLVM][llvm]). Compiling to PTX and to a Linux object works here
  all the same; linking and running do not. I rely on the controls of section 1.
- **Constexpr class objects at namespace scope.** The 13.5 guide allows some of
  them in device code ([5.3.11.4][g135-variables]); the 13.0.2 guide does not.
  Use 13.0.2: the GPU machine has toolkit 13.0.
- **Constexpr host function called from the device.** "Cannot be called" in
  13.0.2 ([18.5.22.4][g-constexpr-f]), "undefined behaviour" in 13.5
  ([5.3.11.3][g135-constexpr]). Both mean: do not.
- **Host function reached through a host/device function.** An error in clang, a
  warning in nvcc, which may drop the call ([LLVM][llvm]). Hence the CMake line
  in section 8.
- **clang as host compiler for C++20.** At least 11 in the installation guide
  ([2.3.2][i-dialects]), at least 10 in the 13.5 guide. Irrelevant with g++ 13.

## 13. Not found, not tested

- No verdict of nvcc, `ptxas` or g++ on any file, and no kernel run.
- No measured double-precision speed of an RTX 3060, and no NVIDIA page that
  states it for this card. The whitepaper is about its larger sibling, the
  GA102; the capability tables cover both.
- The double-precision instructions that `ptxas` spends on a division or a
  square root. The counts in section 7 leave them out.
- Whether nvcc accepts a constexpr host function in a constant expression
  without the experimental option. The documentation says no.

The runs behind the measured numbers are in `$S/work/`: `contract` (fused against
unfused), `cost` (instructions per function), `cmake_stub` (recorded command
line) and `nvcc_controls` (the 70 files).

[llvm]: https://llvm.org/docs/CompileCudaWithLLVM.html
[g-errors]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#error-checking
[g-ub]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#undefined-behavior
[g-math-intro]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#mathematical-functions-appendix
[g-math]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#standard-functions
[g-cpp20]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#c-20-language-features
[g-cpp20-r]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#c-20-features
[g-arch]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#cuda-arch
[g-exceptions]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#exception-handling
[g-parameters]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#function-parameters
[g-arguments]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#global-function-argument-processing
[g-static]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#static-variables-within-function
[g-members]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#function-members
[g-virtual]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#virtual-functions
[g-templates]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#templates
[g-long-double]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#long-double
[g-initlist]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#std-initializer-list
[g-move]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#rvalue-references
[g-constexpr-f]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#constexpr-functions-and-function-templates
[g-constexpr-v]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#constexpr-variables
[g-kernels]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#global-functions-and-function-templates
[g-spaceship]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#three-way-comparison-operator
[g-lambda]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#extended-lambdas
[g-relaxed]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#relaxed-constexpr-expt-relaxed-constexpr
[g-limits]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#features-and-technical-specifications
[g-8x]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#architecture-8-x
[g135-constexpr]: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html#constexpr-functions
[g135-variables]: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html#constexpr-variables
[e-order]: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-device-order
[b-blocks]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-best-practices-guide/index.html#thread-and-block-heuristics
[b-rate]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-best-practices-guide/index.html#throughput-of-native-arithmetic-instructions
[b-math]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-best-practices-guide/index.html#math-libraries
[b-flags]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-best-practices-guide/index.html#precision-related-compiler-flags
[n-relaxed]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-compiler-driver-nvcc/index.html#expt-relaxed-constexpr-expt-relaxed-constexpr
[n-fmad]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-compiler-driver-nvcc/index.html#fmad-true-false-fmad
[n-werror]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-compiler-driver-nvcc/index.html#werror-kind-werror
[n-usage]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-compiler-driver-nvcc/index.html#resource-usage-res-usage
[r-memory]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-runtime-api/group__CUDART__MEMORY.html
[r-types]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-runtime-api/group__CUDART__TYPES.html
[r-sync]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-runtime-api/api-sync-behavior.html
[r-attr]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-runtime-api/structcudaFuncAttributes.html
[i-host]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-installation-guide-linux/index.html#host-compiler-support-policy
[i-dialects]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-installation-guide-linux/index.html#supported-c-dialects
[l-arch]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html#deprecated-architectures
[l-notes]: https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-components
[w-ga102]: https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf
[p-3060]: https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/
[c-325]: https://cmake.org/cmake/help/latest/release/3.25.html#id2
[c-standard]: https://cmake.org/cmake/help/latest/prop_tgt/CUDA_STANDARD.html
[c-arch]: https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html
[c-rdc]: https://cmake.org/cmake/help/latest/prop_tgt/CUDA_SEPARABLE_COMPILATION.html
[c-host]: https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_HOST_COMPILER.html
[s-llvm]: https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.5
[s-nvidia]: https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.2.json
[s-ubuntu]: https://mirrors.edge.kernel.org/ubuntu
[s-docker]: https://hub.docker.com/v2/repositories/nvidia/cuda/tags/13.0.2-devel-ubuntu24.04
