# cuSOLVER Polar Decomposition example

## Description

This code demonstrates a usage of the cuSOLVER Xpolar 64-bit functions for computing the polar decomposition of a m×n matrix (m ≥ n)

_**A** = **U**<sub>p</sub> * **H**_

where `A` is a `m×n` matrix, `Up` is a `m×n` matrix with orthonormal columns, and `H` is a `n×n` symmetric positive semidefinite matrix (Hermitian for the complex data types), using the generic API interface.

```
A = | 1.0 | 2.0 | 3.0 |
    | 4.0 | 5.0 | 6.0 |
    | 7.0 | 8.0 | 10.0 |
    | 1.0 | 0.0 | 1.0 |
```

On exit, `Up` overwrites `A`. The example checks the factors with `|A - Up*H|_F / |A|_F`, `|Up**T*Up - I|_F` and `|H - H**T|_F / |H|_F`. It prints `Check: FAILED` and returns a failure status if `info` is nonzero or one of the three is not finite. The factors are printed and checked only if `info` is zero.

`d_res_nrm` is both an input and an output. The example sets it to a negative value before the call, which selects the default algorithm. A positive value asks the routine to add that value to the diagonal as a perturbation, which is meant for singular matrices. On exit it holds the perturbation that was applied, which bounds `|A - Up*H|_2`.

The routine also returns `|A|_F` and an estimate of the reciprocal condition number of `A`. How the estimate is computed differs between CUDA Toolkit releases, so its value can differ from the output below.

The routine supports `CUDA_R_32F`, `CUDA_R_64F`, `CUDA_C_32F` and `CUDA_C_64F`, with `dataTypeH` and `computeType` equal to `dataTypeA`.

## Supported SM Architectures

All GPUs supported by CUDA Toolkit (https://developer.nvidia.com/cuda-gpus)  

## Supported OSes

Linux  
Windows

## Supported CPU Architecture

x86_64  
arm64-sbsa

## CUDA APIs involved
- [cusolverDnXpolar_bufferSize API](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnxpolar)
- [cusolverDnXpolar API](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnxpolar)

# Building (make)

# Prerequisites
- A Linux/Windows system with recent NVIDIA drivers.
- [CMake](https://cmake.org/download) version 3.18 minimum
- Minimum [CUDA 13.2 Update 1 toolkit](https://developer.nvidia.com/cuda-downloads) is required.

## Build command on Linux
```
$ mkdir build
$ cd build
$ cmake ..
$ make
```
Make sure that CMake finds expected CUDA Toolkit. If that is not the case you can add argument `-DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc` to cmake command.

## Build command on Windows
```
$ mkdir build
$ cd build
$ cmake -DCMAKE_GENERATOR_PLATFORM=x64 ..
$ Open cusolver_examples.sln project in Visual Studio and build
```

# Usage
```
$  ./cusolver_Xpolar_example
```

Sample example output:

```
A = (matlab base-1)
1.00 2.00 3.00
4.00 5.00 6.00
7.00 8.00 10.00
1.00 0.00 1.00
=====
after Xpolar: info = 0
=====
Up = (matlab base-1)
-0.65 -0.03 0.76
0.15 0.49 0.24
0.59 0.43 0.46
0.46 -0.76 0.39
=====
H = (matlab base-1)
4.56 4.20 5.35
4.20 5.85 6.42
5.35 6.42 8.73
=====
applied perturbation = 0.000000E+00
|A|_F = 1.749286E+01
reciprocal condition number estimate = 3.01E-02
=====
|A - Up*H|_F / |A|_F = 5.948339E-16
|Up**T*Up - I|_F = 1.156445E-15
|H - H**T|_F / |H|_F = 0.000000E+00
=====
Check: PASSED
```
