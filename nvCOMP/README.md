# nvCOMP Library API examples and benchmarks

## Introduction

nvCOMP is a CUDA library that features generic compression interfaces to enable developers to use high-performance GPU compressors and decompressors in their applications. Example benchmarking results and a brief description of each algorithm are available on the [nvCOMP Developer Page](https://developer.nvidia.com/nvcomp).

This folder demonstrates the nvCOMP library API usage alongside our performance benchmarks.

More information can be found about the examples [here](examples/) and about the benchmarks [here](benchmarks/)

## Supported SM Architectures

- Volta (SM 7.0)
- Turing (SM 7.5)
- Ampere (SM 8.0, SM 8.6)
- Ada Lovelace (SM 8.9)
- Hopper (SM 9.0)
- Blackwell (SM 10.0, SM 10.1, and SM 12.0)

More information can be found about the architectures and compute capabilities on the official NVIDIA website [here](https://developer.nvidia.com/cuda-gpus).

## Supported OSes

Linux, Windows

## Supported CPU Architectures

x86_64, aarch64

## CUDA APIs involved

[nvCOMP](https://docs.nvidia.com/cuda/nvcomp/index.html)

# Prerequisites
- A Linux or Windows system with recent NVIDIA drivers.
- CUDA 12.x or CUDA 13.x [toolkit](https://developer.nvidia.com/cuda-downloads)
- CMake 3.18 or above
- gcc-8 or above on aarch64 (with C++14 support)
- gcc-9 or above on x86-64 (with C++14 support)
- The latest nvCOMP release from the NVIDIA [developer zone](https://developer.nvidia.com/nvcomp).

## Performance Results

nvCOMP performance numbers are now published in this repository under [benchmarks/results/](benchmarks/results/), for nvCOMP **5.3** and **6.0** on 13 NVIDIA GPU systems (from A10 and L40 up to H200, B200, B300, GB200 and GB300) along with select CPU compression benchmarks.

**What you get:** compression ratio, compression throughput and decompression throughput for ANS, Bitcomp, Cascaded, CRC32, Deflate, GDeflate, GZIP, LZ4, Snappy and Zstd, across standard datasets and chunk sizes. 

**How to access them:**
- Open the version folder ([`nvcomp_v6.0_perf`](benchmarks/results/nvcomp_v6.0_perf/), [`nvcomp_v5.3_perf`](benchmarks/results/nvcomp_v5.3_perf/)). Each contains a `README.md` (caveats, column dictionary, option glossary) and one CSV per GPU, plus a `Systems` CSV describing the test machines and a `CPU_Benchmarks` CSV.
- The input files are described in [dataset_reference.md](benchmarks/results/dataset_reference.md).

### Agent-friendly

The results are designed to be queried by AI coding agents as well as people. The [nvcomp-perf-results](benchmarks/results/nvcomp-perf-results/SKILL.md) skill teaches an agent how to read and interpret the CSVs. For example, to install it for Claude Code, copy the folder to `~/.claude/skills/` (or `<your-project>/.claude/skills/`):

```bash
mkdir -p ~/.claude/skills
cp -r benchmarks/results/nvcomp-perf-results ~/.claude/skills/
```

Then run `/nvcomp-perf-results <path to a results folder>` (one path per version for comparisons) and ask in plain language, for example: *"Which codec has the best decompression throughput on H100 for Silesia, and what is its compression ratio?"* or *"How did LZ4 compression throughput change between nvCOMP 5.3 and 6.0 on B200?"*
