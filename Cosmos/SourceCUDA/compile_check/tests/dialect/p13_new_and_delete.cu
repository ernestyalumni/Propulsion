// nvcc: accept; the library's contract forbids it
__global__ void kernel(double* const v, const int n)
{
  double* const buffer {new double[n]};
  for (int i {0}; i < n; ++i) { buffer[i] = v[i]; }
  v[threadIdx.x] = buffer[n / 2];
  delete[] buffer;
}
