#!/usr/bin/env bash
#-------------------------------------------------------------------------------
# run_controls.sh [path of check_cuda.sh]
#
# Does check_cuda.sh accept what it must and refuse what it must? Every file
# below states on its first line what NVIDIA's documentation or the library's
# contract says about it. Exit status 0 when all verdicts are as expected.
#-------------------------------------------------------------------------------
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
check="${1:-$here/../check_cuda.sh}"
export CHECK_CUDA_OUT="$here/../work/controls"
wrong=0

expect()  # <pass|fail> <pattern the output must contain> <file> [flags]
{
  local verdict="$1" pattern="$2" file="$3" log status got
  shift 3
  log="$("$check" "$here/$file" "$@" 2>&1)"
  status=$?
  case $status in 0) got=pass ;; 1) got=fail ;; *) got="status $status" ;; esac
  if [ "$got" = "$verdict" ] && grep -q -- "$pattern" <<< "$log"; then
    printf 'ok     %-5s %s\n' "$got" "$file $*"
  else
    wrong=$((wrong + 1))
    printf 'WRONG  %-5s %s (expected %s with "%s")\n%s\n' \
      "$got" "$file" "$verdict" "$pattern" "$log"
  fi
}

# The two controls the check was built for.
expect pass 'kernel rotate_vectors(' fixed_size_kernel.cu -Werror
expect fail 'call to __host__ function' host_only_call.cu
expect pass 'kernel void step_batch<double' rigid_body_kernel.cu -Werror
# The program shown in CUDA-NOTES.md.
expect pass 'kernel void body_to_inertial_batch<double' \
  batch_project/batch_example.cu -Werror

# Accepted by nvcc's documentation.
for file in p05 p08 p09 p20 p23 p24 p25 p31 p32 p36 p41 p42 p44 p46 p52 p53 p54; do
  expect pass 'rules   ok' "dialect/$(cd "$here/dialect" && ls ${file}_*.cu)"
done

# Refused by the compiler: wrong side, exceptions, host library.
for file in p01 p02 p03 p04 p18 p22 p26 p28 p37 p38 p45; do
  expect fail '__host__ function' \
    "dialect/$(cd "$here/dialect" && ls ${file}_*.cu)"
done
expect fail "cannot use 'throw'" dialect/p10_throw_reached_from_device.cu
expect fail 'reference to __host__ variable' dialect/p27_host_global_variable.cu
expect fail 'nvcc-compat' dialect/p19_host_and_device_overloads.cu

# Compiled by clang, refused by the PTX report.
expect fail 'not defined in this file' dialect/p11_undefined_device_function.cu
expect fail 'is recursive' dialect/p12_recursion.cu
expect fail 'allocates memory' dialect/p13_new_and_delete.cu
expect fail 'the limit is 32764' dialect/p16_kernel_parameters_too_large.cu
expect fail 'no kernel in the PTX' \
  dialect/p39_kernel_template_never_instantiated.cu

# Compiled by clang, refused by the rules.
for file in p06 p07 p29 p30 p33 p40 p43; do
  expect fail 'custom-nvcc-host-variable' \
    "dialect/$(cd "$here/dialect" && ls ${file}_*.cu)"
done
expect fail 'custom-nvcc-kernel-reference-parameter' \
  dialect/p14_kernel_parameter_by_reference.cu
expect fail 'custom-nvcc-polymorphic-kernel-parameter' \
  dialect/p15_polymorphic_kernel_parameter.cu
for file in p17 p21 p48 p50; do
  expect fail 'custom-nvcc-kernel-template-argument' \
    "dialect/$(cd "$here/dialect" && ls ${file}_*.cu)"
done
for file in p49 p51; do
  expect fail 'custom-nvcc-kernel-declaration' \
    "dialect/$(cd "$here/dialect" && ls ${file}_*.cu)"
done
expect fail 'custom-nvcc-long-double' dialect/p47_long_double.cu
for file in p34 p35; do
  expect fail 'custom-nvcc-math-function' \
    "dialect/$(cd "$here/dialect" && ls ${file}_*.cu)"
done

# All six references in p43 are found, not only the first.
found="$(grep -c 'custom-nvcc-host-variable' \
  "$CHECK_CUDA_OUT/p43_references_to_scalar_constants.rules.log")"
if [ "$found" = 6 ]; then
  echo "ok     6 findings in p43_references_to_scalar_constants.cu"
else
  wrong=$((wrong + 1))
  echo "WRONG  $found findings in p43_references_to_scalar_constants.cu, not 6"
fi

# With nvcc --expt-relaxed-constexpr these are allowed.
export CHECK_CUDA_RELAXED=1
for file in p01 p03 p04 p18 p28; do
  expect pass 'rules   ok' "dialect/$(cd "$here/dialect" && ls ${file}_*.cu)"
done
unset CHECK_CUDA_RELAXED

echo "wrong verdicts: $wrong"
[ "$wrong" = 0 ]
