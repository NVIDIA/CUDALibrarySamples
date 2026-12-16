# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.18.0 FATAL_ERROR)

project(cublasSamples LANGUAGES C CXX CUDA)

add_subdirectory(Level-1/amax)
add_subdirectory(Level-1/amin)
add_subdirectory(Level-1/asum)
add_subdirectory(Level-1/axpy)
add_subdirectory(Level-1/copy)
add_subdirectory(Level-1/dot)
add_subdirectory(Level-1/nrm2)
add_subdirectory(Level-1/rot)
add_subdirectory(Level-1/rotg)
add_subdirectory(Level-1/rotm)
add_subdirectory(Level-1/rotmg)
add_subdirectory(Level-1/scal)
add_subdirectory(Level-1/swap)

add_subdirectory(Level-2/gbmv)
add_subdirectory(Level-2/gemv)
add_subdirectory(Level-2/ger)
add_subdirectory(Level-2/hbmv)
add_subdirectory(Level-2/hemv)
add_subdirectory(Level-2/her)
add_subdirectory(Level-2/her2)
add_subdirectory(Level-2/hpmv)
add_subdirectory(Level-2/hpr)
add_subdirectory(Level-2/hpr2)
add_subdirectory(Level-2/sbmv)
add_subdirectory(Level-2/spmv)
add_subdirectory(Level-2/spr)
add_subdirectory(Level-2/spr2)
add_subdirectory(Level-2/symv)
add_subdirectory(Level-2/syr)
add_subdirectory(Level-2/syr2)
add_subdirectory(Level-2/tbmv)
add_subdirectory(Level-2/tbsv)
add_subdirectory(Level-2/tpmv)
add_subdirectory(Level-2/tpsv)
add_subdirectory(Level-2/trmv)
add_subdirectory(Level-2/trsv)

add_subdirectory(Level-3/gemm)
add_subdirectory(Level-3/gemm3m)
add_subdirectory(Level-3/gemmBatched)
add_subdirectory(Level-3/gemmGroupedBatched)
add_subdirectory(Level-3/gemmStridedBatched)
add_subdirectory(Level-3/hemm)
add_subdirectory(Level-3/her2k)
add_subdirectory(Level-3/herk)
add_subdirectory(Level-3/herkx)
add_subdirectory(Level-3/symm)
add_subdirectory(Level-3/syr2k)
add_subdirectory(Level-3/syrk)
add_subdirectory(Level-3/syrkx)
add_subdirectory(Level-3/trmm)
add_subdirectory(Level-3/trsm)
add_subdirectory(Level-3/trsmBatched)

add_subdirectory(Extensions/AxpyEx)
add_subdirectory(Extensions/Cherk3mEx)
add_subdirectory(Extensions/CherkEx)
add_subdirectory(Extensions/Csyrk3mEx)
add_subdirectory(Extensions/CsyrkEx)
add_subdirectory(Extensions/DotEx)
add_subdirectory(Extensions/GemmBatchedEx)
add_subdirectory(Extensions/GemmEx)
add_subdirectory(Extensions/GemmExAutoTuning)
add_subdirectory(Extensions/GemmGroupedBatchedEx)
add_subdirectory(Extensions/GemmStridedBatchedEx)
add_subdirectory(Extensions/Nrm2Ex)
add_subdirectory(Extensions/RotEx)
add_subdirectory(Extensions/ScalEx)
add_subdirectory(Extensions/dgmm)
add_subdirectory(Extensions/geam)
add_subdirectory(Extensions/tpttr)
add_subdirectory(Extensions/trttp)

add_subdirectory(Emulation/bf16x9_gemmEx)
add_subdirectory(Emulation/bf16x9_sgemm)
add_subdirectory(Emulation/dgemm_dynamic)
add_subdirectory(Emulation/dgemm_fixed)
add_subdirectory(Emulation/gemmEx_dynamic)
add_subdirectory(Emulation/gemmEx_fixed)
add_subdirectory(Emulation/zgemm_dynamic)
add_subdirectory(Emulation/zgemm_fixed)

add_subdirectory(Emulation/gemm_grading)
