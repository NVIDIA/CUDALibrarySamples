/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "BatchData.h"
#include "nvcomp.h"

// Forward declarations of helper functions.
static uint32_t reverse(uint32_t x);
static uint64_t reverse(uint64_t x);
template <typename CrcT, typename SpecT>
static CrcT cpu_crc(const SpecT &spec, size_t n, const void *m_);

// Per-width API bindings.
struct CRC32API
{
  using CrcT = uint32_t;
  using SpecT = nvcompCRC32Spec_t;
  using KernelConfT = nvcompCRC32KernelConf_t;

  static constexpr const char *NAME = "CRC32";

  static const SpecT &spec() { return nvcompCRC32; }

  static nvcompStatus_t
  heuristicConf(size_t num_chunks, size_t max_chunk_bytes, KernelConfT *kernel_conf, cudaStream_t stream)
  {
    return nvcompBatchedCRC32GetHeuristicConf(
      nvcompCRC32IgnoredInputChunkBytes,
      num_chunks,
      kernel_conf,
      max_chunk_bytes,
      stream
    );
  }

  static nvcompStatus_t run(
    const void *const *chunk_ptrs,
    const size_t *chunk_sizes,
    size_t num_chunks,
    CrcT *crcs,
    const KernelConfT &kernel_conf,
    cudaStream_t stream
  )
  {
    return nvcompBatchedCRC32Async(
      chunk_ptrs,
      chunk_sizes,
      num_chunks,
      crcs,
      nvcompBatchedCRC32Opts_t{spec(), kernel_conf, {}},
      nvcompCRC32OnlySegment,
      /*device_statuses=*/nullptr,
      stream
    );
  }
};

struct CRC64API
{
  using CrcT = uint64_t;
  using SpecT = nvcompCRC64Spec_t;
  using KernelConfT = nvcompCRC64KernelConf_t;

  static constexpr const char *NAME = "CRC64";

  static const SpecT &spec() { return nvcompCRC64_NVME; }

  static nvcompStatus_t
  heuristicConf(size_t num_chunks, size_t max_chunk_bytes, KernelConfT *kernel_conf, cudaStream_t stream)
  {
    return nvcompBatchedCRC64GetHeuristicConf(
      nvcompCRC64IgnoredInputChunkBytes,
      num_chunks,
      kernel_conf,
      max_chunk_bytes,
      stream
    );
  }

  static nvcompStatus_t run(
    const void *const *chunk_ptrs,
    const size_t *chunk_sizes,
    size_t num_chunks,
    CrcT *crcs,
    const KernelConfT &kernel_conf,
    cudaStream_t stream
  )
  {
    return nvcompBatchedCRC64Async(
      chunk_ptrs,
      chunk_sizes,
      num_chunks,
      crcs,
      nvcompBatchedCRC64Opts_t{spec(), kernel_conf, {}},
      nvcompCRC64OnlySegment,
      /*device_statuses=*/nullptr,
      stream
    );
  }
};

template <typename API>
static void
run_example(const std::vector<std::vector<char>> &data, size_t warmup_iteration_count, size_t total_iteration_count)
{
  using CrcT = typename API::CrcT;

  assert(!data.empty());
  if (warmup_iteration_count >= total_iteration_count)
  {
    throw std::runtime_error("ERROR: the total iteration count must be greater than the warmup iteration count");
  }

  size_t total_bytes = 0;
  for (const std::vector<char> &part : data)
  {
    total_bytes += part.size();
  }

  std::cout << "----------" << std::endl;
  std::cout << "CRC: " << API::NAME << std::endl;
  std::cout << "files: " << data.size() << std::endl;
  std::cout << "total size (B): " << total_bytes << std::endl;

  const size_t chunk_size = 1 << 16;

  // For consistency with compression examples, the input data set is split into
  // chunks and the CRC value of each chunk is computed.
  BatchDataCPU input_data_cpu(data, chunk_size);
  const size_t chunk_count = input_data_cpu.size();
  std::cout << "chunks: " << chunk_count << std::endl;

  // Create CUDA stream
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  // CUDA events to measure calculation time
  cudaEvent_t start, end;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&end));

  // Copy the input data to the GPU.
  BatchData input_data(input_data_cpu, /*copy_data=*/true, /*alignment=*/1);

  // Create CRC output buffer.
  // Note: the Thrust device vector header is included in BatchData.h in a way
  // that works around a known issue with MSVC debug iterators.
  thrust::device_vector<CrcT> crc_values(chunk_count);

  // Heuristically determine the optimal kernel configuration.
  typename API::KernelConfT kernel_conf{};
  if (API::heuristicConf(chunk_count, chunk_size, &kernel_conf, stream) != nvcompSuccess)
  {
    throw std::runtime_error(std::string("ERROR: nvcompBatched") + API::NAME + "GetHeuristicConf() not successful");
  }

  auto calc_crc = [&]() {
    if (API::run(input_data.ptrs(), input_data.sizes(), chunk_count, crc_values.data().get(), kernel_conf, stream) !=
        nvcompSuccess)
    {
      throw std::runtime_error(std::string("ERROR: nvcompBatched") + API::NAME + "Async() not successful");
    }
  };

  // Run warm-up CRC computation
  for (size_t iter = 0; iter < warmup_iteration_count; ++iter)
  {
    calc_crc();
  }

  // Re-run CRC computation to get throughput
  CUDA_CHECK(cudaEventRecord(start, stream));
  for (size_t iter = warmup_iteration_count; iter < total_iteration_count; ++iter)
  {
    calc_crc();
  }
  CUDA_CHECK(cudaEventRecord(end, stream));

  // Compute reference CRC values on the CPU.
  std::vector<CrcT> ref_crc_values(chunk_count);
  for (size_t i = 0; i < chunk_count; ++i)
  {
    ref_crc_values[i] = cpu_crc<CrcT>(API::spec(), input_data_cpu.sizes()[i], input_data_cpu.ptrs()[i]);
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));

  // Validate CRC values computed on the GPU against reference values.
  if (crc_values != ref_crc_values)
  {
    throw std::runtime_error(std::string("Failed to validate computed ") + API::NAME + " values");
  }
  else
  {
    std::cout << API::NAME << " values validated :)" << std::endl;
  }

  float ms;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
  ms /= total_iteration_count - warmup_iteration_count;

  double crc_throughput = ((double)total_bytes / ms) * 1e-6;
  std::cout << API::NAME << " throughput (GB/s): " << crc_throughput << std::endl;

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(end));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

static uint32_t reverse(uint32_t x)
{
  x = (((x & 0xaaaaaaaa) >> 1) | ((x & 0x55555555) << 1));
  x = (((x & 0xcccccccc) >> 2) | ((x & 0x33333333) << 2));
  x = (((x & 0xf0f0f0f0) >> 4) | ((x & 0x0f0f0f0f) << 4));
  x = (((x & 0xff00ff00) >> 8) | ((x & 0x00ff00ff) << 8));

  return ((x >> 16) | (x << 16));
}

static uint64_t reverse(uint64_t x)
{
  return (static_cast<uint64_t>(reverse(static_cast<uint32_t>(x))) << 32) | reverse(static_cast<uint32_t>(x >> 32));
}

template <typename CrcT, typename SpecT>
static CrcT cpu_crc(const SpecT &spec, size_t n, const void *m_)
{
  constexpr int CRC_BITS = std::numeric_limits<CrcT>::digits;
  constexpr CrcT CRC_MSB = CrcT{1} << (CRC_BITS - 1);

  const unsigned char *m = static_cast<const unsigned char *>(m_);
  CrcT crc = spec.init;

  while (n--)
  {
    const CrcT byte = *m++;
    crc ^= spec.ref_in ? reverse(byte) : (byte << (CRC_BITS - 8));
    for (int i = 0; i < 8; i++)
    {
      crc = (crc << 1) ^ ((crc & CRC_MSB) ? spec.poly : 0);
    }
  }

  if (spec.ref_out)
  {
    crc = reverse(crc);
  }

  return crc ^ spec.xorout;
}

int main(int argc, char *argv[])
{
  std::vector<std::string> file_names;
  int crc_width = 32;

  size_t warmup_iteration_count = 2;
  size_t total_iteration_count = 5;

  do
  {
    if (argc < 3)
    {
      break;
    }

    int i = 1;
    while (i < argc)
    {
      const char *current_argv = argv[i++];
      if (strcmp(current_argv, "-w") == 0)
      {
        if (i >= argc)
        {
          std::cerr << "Missing value for argument '-w <32|64>'" << std::endl;
          return 1;
        }
        crc_width = atoi(argv[i++]);
      }
      else if (strcmp(current_argv, "-f") == 0)
      {
        // parse until next `-` argument
        while (i < argc && argv[i][0] != '-')
        {
          file_names.emplace_back(argv[i++]);
        }
      }
      else
      {
        std::cerr << "Unknown argument: " << current_argv << std::endl;
        return 1;
      }
    }
  } while (0);

  if (crc_width != 32 && crc_width != 64)
  {
    std::cerr << "CRC width must be 32 or 64 via '-w <32|64>'" << std::endl;
    return 1;
  }

  if (file_names.empty())
  {
    std::cerr << "Must specify at least one file via '-f <file>'" << std::endl;
    return 1;
  }

  auto data = multi_file(file_names);

  if (crc_width == 32)
  {
    run_example<CRC32API>(data, warmup_iteration_count, total_iteration_count);
  }
  else
  {
    run_example<CRC64API>(data, warmup_iteration_count, total_iteration_count);
  }

  return 0;
}
