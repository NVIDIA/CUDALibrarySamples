/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cub/device/device_for.cuh>

#include <thrust/device_vector.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmark_common.h"
#include "custom_criterion.hpp"
#include "nvbench/nvbench.cuh"
#include "nvcomp.h"

NVBENCH_REGISTER_CRITERION(total_time_criterion);

namespace
{
// this mixer below is the replacement of the previously used curand
// splitmix64 finalizer: a good 64->64 bit mixer, cheap on device
inline __device__ uint32_t mix(uint64_t x)
{
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return static_cast<uint32_t>(x ^ (x >> 31));
}

__global__ void fill_random_kernel(uint32_t *out, size_t n, uint64_t seed)
{
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
  {
    out[i] = mix(seed ^ i);
  }
}

} // namespace

void initialize_data(void *storage_buf, size_t storage_size, cudaStream_t stream)
{
  constexpr uint64_t PSEUDORANDOM_SEED = 42;

  assert(storage_size % sizeof(uint32_t) == 0);
  const size_t num_uint32 = storage_size / sizeof(uint32_t);
  if (num_uint32 == 0)
  {
    return;
  }

  constexpr size_t BLOCK_SIZE = 256;
  const size_t grid = std::min<size_t>((num_uint32 + BLOCK_SIZE - 1) / BLOCK_SIZE, 4096);

  fill_random_kernel<<<static_cast<unsigned int>(grid), BLOCK_SIZE, 0, stream>>>(
    static_cast<uint32_t *>(storage_buf),
    num_uint32,
    PSEUDORANDOM_SEED
  );
  CUDA_CHECK(cudaGetLastError());
}

// Per-width API bindings.
struct CRC32Bench
{
  using CrcT = uint32_t;
  using KernelConfT = nvcompCRC32KernelConf_t;

  static constexpr const char *NAME = "CRC32";

  static nvcompStatus_t searchConf(
    const void *const *chunk_ptrs,
    const size_t *chunk_sizes,
    size_t num_chunks,
    CrcT *crcs,
    KernelConfT *kernel_conf,
    cudaStream_t stream
  )
  {
    return nvcompBatchedCRC32SearchConf(chunk_ptrs, chunk_sizes, num_chunks, crcs, nvcompCRC32, kernel_conf, stream);
  }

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
      nvcompBatchedCRC32Opts_t{nvcompCRC32, kernel_conf, {}},
      nvcompCRC32OnlySegment,
      /*device_statuses=*/nullptr,
      stream
    );
  }
};

struct CRC64Bench
{
  using CrcT = uint64_t;
  using KernelConfT = nvcompCRC64KernelConf_t;

  static constexpr const char *NAME = "CRC64";

  static nvcompStatus_t searchConf(
    const void *const *chunk_ptrs,
    const size_t *chunk_sizes,
    size_t num_chunks,
    CrcT *crcs,
    KernelConfT *kernel_conf,
    cudaStream_t stream
  )
  {
    return nvcompBatchedCRC64SearchConf(chunk_ptrs, chunk_sizes, num_chunks, crcs, nvcompCRC64_NVME, kernel_conf, stream);
  }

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
      nvcompBatchedCRC64Opts_t{nvcompCRC64_NVME, kernel_conf, {}},
      nvcompCRC64OnlySegment,
      /*device_statuses=*/nullptr,
      stream
    );
  }
};

NVBENCH_DECLARE_TYPE_STRINGS(CRC32Bench, "CRC32", "CRC32");
NVBENCH_DECLARE_TYPE_STRINGS(CRC64Bench, "CRC64", "CRC64");

namespace
{
// Set by --search-conf: search for the kernel configuration instead of using the library heuristic.
bool search_conf = false;
} // namespace

template <typename Bench>
void run_benchmark(nvbench::state &state, nvbench::type_list<Bench>)
{
  using CrcT = typename Bench::CrcT;

  const auto buf_size = static_cast<size_t>(state.get_int64("BufSize"));
  const auto buf_count = static_cast<size_t>(state.get_int64("BufCount"));
  const size_t total_bytes = buf_size * buf_count;

  // Device buffers owned by this state, so they are freed on the state's device before the CUDA context goes away.
  thrust::device_vector<uint8_t> data;
  thrust::device_vector<const void *> chunk_ptrs_d;
  thrust::device_vector<size_t> chunk_sizes_d;
  thrust::device_vector<CrcT> crcs_d;
  const size_t data_bytes = nvcomp::roundUpTo(total_bytes, sizeof(uint32_t)); // initialize_data works on 32-bit words
  try
  {
    data.resize(data_bytes);
    chunk_ptrs_d.resize(buf_count);
    chunk_sizes_d.resize(buf_count);
    crcs_d.resize(buf_count);
  }
  catch (const std::bad_alloc &)
  {
    state.skip("Not enough GPU memory for this buffer size and count.");
    return;
  }
  auto *const data_ptr = thrust::raw_pointer_cast(data.data());
  auto *const chunk_ptrs = thrust::raw_pointer_cast(chunk_ptrs_d.data());
  auto *const chunk_sizes = thrust::raw_pointer_cast(chunk_sizes_d.data());
  auto *const crcs = thrust::raw_pointer_cast(crcs_d.data());

  // The setup below runs on the state's stream, in order, and is synchronized once after the configuration is chosen.
  const cudaStream_t stream = state.get_cuda_stream().get_stream();
  initialize_data(data_ptr, data_bytes, stream);

  // Chunk i starts at i * buf_size and all chunks have the same size.
  CUDA_CHECK(
    cub::DeviceFor::Bulk(
      buf_count,
      [data_ptr, chunk_ptrs, chunk_sizes, buf_size] __device__(size_t i) {
        chunk_ptrs[i] = data_ptr + i * buf_size;
        chunk_sizes[i] = buf_size;
      },
      stream
    )
  );

  // Pick the kernel configuration outside of the timed region: the library heuristic, or a search if requested.
  typename Bench::KernelConfT kernel_conf{};
  const nvcompStatus_t conf_status =
    search_conf ? Bench::searchConf(chunk_ptrs, chunk_sizes, buf_count, crcs, &kernel_conf, stream)
                : Bench::heuristicConf(buf_count, buf_size, &kernel_conf, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (conf_status != nvcompSuccess)
  {
    state.skip(
      std::string("nvcompBatched") + Bench::NAME + (search_conf ? "SearchConf" : "GetHeuristicConf") + " failed."
    );
    return;
  }

  // One element is one byte, so Elem/s is bytes/s; the total is also shown as a human-readable size.
  state.add_element_count(total_bytes);
  state.add_buffer_size(total_bytes, "nv/crc/total_bytes", "Total");

  nvcomp::exec_or_waive_on_oom(state, nvbench::exec_tag::no_batch, [&](nvbench::launch &launch) {
    const nvcompStatus_t status =
      Bench::run(chunk_ptrs, chunk_sizes, buf_count, crcs, kernel_conf, launch.get_stream());
    if (status != nvcompSuccess)
    {
      throw std::runtime_error(std::string("nvcompBatched") + Bench::NAME + "Async failed.");
    }
  });
}

using crc_types = nvbench::type_list<CRC32Bench, CRC64Bench>;

// The default sweep covers 32 KiB - 1 GiB buffers and 1 - 32 Ki buffers in x32 steps.
NVBENCH_BENCH_TYPES(run_benchmark, NVBENCH_TYPE_AXES(crc_types))
  .set_name("CRC")
  .set_stopping_criterion("total-time-criterion")
  .set_criterion_param_float64("total-time", 1.0)
  .set_timeout(10.0)
  .set_type_axes_names({"Width"})
  .add_int64_power_of_two_axis("BufSize", nvbench::range(15, 30, 5))
  .add_int64_power_of_two_axis("BufCount", nvbench::range(0, 15, 5));

int main(int argc, char *argv[])
{
  // Default to a single GPU (device 0)

  std::vector<char *> nvbench_argv(argv, argv + argc);
  // --search-conf is not an NVBench option: consume it here.
  const auto search_flag = std::find_if(nvbench_argv.begin() + 1, nvbench_argv.end(), [](const char *arg) {
    return std::string(arg) == "--search-conf";
  });
  if (search_flag != nvbench_argv.end())
  {
    search_conf = true;
    nvbench_argv.erase(search_flag);
  }
  nvcomp::default_to_single_device(nvbench_argv);
  int nvbench_argc = static_cast<int>(nvbench_argv.size());

  NVBENCH_MAIN_BODY(nvbench_argc, nvbench_argv.data());
}
