# nvCOMP performance results

**nvCOMP version:** v6.0  
**Generated:** 2026-12-09 16:54  
**GPU systems (one CSV file each):** B200_192GB_HBM3e, B300_288GB_HBM3e, GB200_NVL4, GB300, H200_141GB_HBM3e, H20, H100_NVL, H100_PCIe, A100-SXM4-80GB, RTX_PRO_6000_Blackwell_Server, L40S, L40, A10  
**Total benchmark rows:** 9979  
**Agent guide:** See [SKILL.md](../nvcomp-perf-results/SKILL.md) (distributed with these files) for how to query and interpret them.  

## Caveats

1. Each row is a single benchmark run on one machine; noise is the relative noise within that run (comp/decomp_noise_pct), not a spread across repeated runs.
2. CPU_Benchmarks rows are timed on the host CPU (CPU time columns). The same CPU model can appear for several systems.
3. CPU clocks are nominal base/turbo values (Grace CPUs have no published base/turbo, left blank). 'whole-run avg' columns in the Systems CSV are monitoring averages over the entire run, not per benchmark.
4. Option meanings are version specific and binary specific (e.g. -n is ANS states-per-lane in benchmark_ans_chunked >= 6.0).

## Column dictionary (GPU CSV files)

| Column | Meaning |
|---|---|
| gpu_name | GPU the benchmark ran on (see the Systems table). |
| cpu_model | Host CPU model of the machine the GPU was in. CPU benchmarks ran on this CPU. |
| nvcomp_version | nvCOMP release under test, e.g. v5.3. |
| algorithm | Compression algorithm benchmarked (ans, bitcomp, cascaded, crc32, deflate, gdeflate, gzip, lz4, snappy, zstd). |
| binary | Executable name only (no directory), e.g. benchmark_lz4_chunked. |
| variant | Binary flavour: chunked, streaming, lossy, cpu, or crc32. |
| options_cmdline | Exact options passed to the binary (reproducible), with absolute paths removed (-f, --csv and -o are reduced to file names). |
| dataset | Input file name (last path component of -f). |
| chunk_size_bytes | Chunk size used when splitting the uncompressed data, in bytes (-p/--chunk_size). |
| datatype | Element datatype (-t) if given, e.g. float16, char, ushort. When -t is omitted it is filled with the binary's default from its --help (e.g. char for ANS and LZ4); v5.3 lossy Bitcomp (--fp 16/32/64) is derived as float16/32/64. Binaries with no type option stay blank. |
| compression_ratio | Uncompressed size / compressed size (higher is better). |
| compression_throughput_GBps | Compression throughput in GB/s = input_bytes / compression time (GPU time in GPU CSV files, CPU time in CPU_Benchmarks). Decimal GB (1e9 bytes). |
| decompression_throughput_GBps | Decompression throughput in GB/s = uncompressed bytes / decompression time (same time basis). |
| other_metrics | Extra metrics that do not fit the three standard columns (CRC32 rows: one throughput per buffer size). |
| input_bytes | Benchmark input size in bytes after any replication by -x. |
| comp_time_ms | Mean compression time in milliseconds (GPU time in GPU CSV files, CPU time in CPU_Benchmarks). Kept so absolute latency does not have to be derived from GB/s and input_bytes. |
| comp_noise_pct | Relative noise of the compression timing, percent: the noise within this single measurement (across its samples), not a spread across repeated runs. |
| comp_samples | Number of timing samples taken for compression. |
| decomp_time_ms | Mean decompression time in milliseconds (same time basis). |
| decomp_noise_pct | Relative noise of the decompression timing, percent: the noise within this single measurement (across its samples), not a spread across repeated runs. |
| decomp_samples | Number of timing samples taken for decompression. |

## Column dictionary (CPU_Benchmarks CSV: same columns as GPU CSV files, with gpu_name replaced by system_gpu_name, plus)

| Column | Meaning |
|---|---|
| system_gpu_name | Name of the GPU installed in the machine that ran this CPU benchmark (identifies the system, matching gpu_name in the Systems file; the benchmark itself used the host CPU, so the GPU has no effect on these results). |
| cpu_model | Host CPU model the benchmark ran on. |
| cpu_vendor | CPU vendor. |
| cpu_architecture | CPU microarchitecture / ISA. |
| cpu_base_clock_mhz | Nominal CPU base clock in MHz (blank for Grace: not published). |
| cpu_turbo_clock_mhz | Nominal CPU max turbo clock in MHz (blank for Grace). |
| cpu_threads | Number of CPU hardware threads enabled in the system. |
| cpu_sockets | Number of CPU sockets enabled. |
| cpu_smt | SMT (Simultaneous Multithreading) On/Off. |
| system_memory_gb | System memory in GB. |
| os_kernel | OS kernel version. |


## Files

| File | Contents |
|---|---|
| `README.md` | This file: caveats, column dictionary, notes on the Systems file and the option glossary. |
| `nvcomp_v6.0_perf_Systems.csv` | One row per GPU system: CPU, GPU, driver and run configuration. |
| `nvcomp_v6.0_perf_B200_192GB_HBM3e.csv` | 935 GPU benchmark rows on B200_192GB_HBM3e. |
| `nvcomp_v6.0_perf_B300_288GB_HBM3e.csv` | 935 GPU benchmark rows on B300_288GB_HBM3e. |
| `nvcomp_v6.0_perf_GB200_NVL4.csv` | 935 GPU benchmark rows on GB200_NVL4. |
| `nvcomp_v6.0_perf_GB300.csv` | 935 GPU benchmark rows on GB300. |
| `nvcomp_v6.0_perf_H200_141GB_HBM3e.csv` | 647 GPU benchmark rows on H200_141GB_HBM3e. |
| `nvcomp_v6.0_perf_H20.csv` | 647 GPU benchmark rows on H20. |
| `nvcomp_v6.0_perf_H100_NVL.csv` | 647 GPU benchmark rows on H100_NVL. |
| `nvcomp_v6.0_perf_H100_PCIe.csv` | 647 GPU benchmark rows on H100_PCIe. |
| `nvcomp_v6.0_perf_A100-SXM4-80GB.csv` | 647 GPU benchmark rows on A100-SXM4-80GB. |
| `nvcomp_v6.0_perf_RTX_PRO_6000_Blackwell_Server.csv` | 647 GPU benchmark rows on RTX_PRO_6000_Blackwell_Server. |
| `nvcomp_v6.0_perf_L40S.csv` | 647 GPU benchmark rows on L40S. |
| `nvcomp_v6.0_perf_L40.csv` | 647 GPU benchmark rows on L40. |
| `nvcomp_v6.0_perf_A10.csv` | 647 GPU benchmark rows on A10. |
| `nvcomp_v6.0_perf_CPU_Benchmarks.csv` | 416 CPU-only benchmark rows with host-CPU details. |

## Systems file

`nvcomp_v6.0_perf_Systems.csv` has one row per GPU system; `results_file` is the name of that system's GPU benchmark CSV file. Columns from sm_version to registers_per_block are the GPU device details printed before the benchmarks start (SM version, number of SMs, default SM clock, memory bus, shared memory, L2, registers). `chunk_sizes_in_results` lists every chunk size (bytes) that appears in this system's GPU results file. 'run:' columns are the run configuration (algorithms, min samples, timeout, throttle threshold in % of default clock, minimum input size, hardware decompression engine availability).

## Options glossary

Meanings come from each benchmark binary's own `--help` output for this version. Common options first, then per-format options.

### Common options

- `--csv`: Write CSV output to a file, or "stdout" / "stderr". Applies to: ans, bitcomp, bitcomp_cpu, cascaded, deflate, gdeflate, gzip, gzip_streaming, lz4, snappy, zstd.
- `--db` (`--decompress_backend`): Decompression backend to use : Best available (0), HW (1) or CUDA (2). Default is best available. Applies to: deflate, gzip, lz4, snappy.
- `--min-samples`: Gather at least `<count>` samples per measurement before checking any other stopping criterion besides the timeout. Default is 10 samples. Applies to the most recent `--benchmark`, or all benchmarks if specified before any `--benchmark` arguments. Applies to: ans, bitcomp, bitcomp_cpu, cascaded, deflate, gdeflate, gzip, gzip_streaming, lz4, snappy, zstd.
- `--throttle-threshold`: Set the GPU throttle threshold as percentage of the device's default clock rate. Default is 75. Set to 0 to disable throttle detection entirely. Applies to: ans, bitcomp, bitcomp_cpu, cascaded, deflate, gdeflate, gzip, gzip_streaming, lz4, snappy, zstd.
- `--timeout`: Measurements will timeout after `<seconds>` have elapsed. Default is 15 seconds. `<seconds>` is walltime, not accumulated sample time. Applies to: ans, bitcomp, bitcomp_cpu, cascaded, deflate, gdeflate, gzip, gzip_streaming, lz4, snappy, zstd.
- `-f` (`--input_file`): The list of inputs files. All files must start with a character other than '-'. Applies to: ans, bitcomp, cascaded, deflate, gdeflate, gzip, lz4, snappy, zstd.
- `-p` (`--chunk_size`): Chunk size when splitting uncompressed data. Default: 65536. Applies to: ans, bitcomp, cascaded, deflate, gdeflate, gzip, lz4, snappy, zstd.
- `-x` (`--duplicate_data`): Clone uncompressed chunks multiple times (scale factor, 1x means no duplication). Default: 0. Applies to: ans, bitcomp, cascaded, deflate, gdeflate, gzip, lz4, snappy, zstd.

### `ans` options

- `-n` (`--states-per-lane`): Interleaved rANS states per lane: 0 (auto, default), 1 (single stream), or 2 (two streams).
- `-s` (`--max-sub-chunk-count`): Maximum sub-chunk count. Must be a power-of-2 in [4, 64] or zero (default).
- `-t` (`--type`): ANS data type to use. Must be one of (u)char, float16, float32, or float8_e4m3. Default: char.

### `bitcomp` options

- `--alg` (`--algorithm`): Bitcomp algorithm to use (0 or 1). Default: 0.
- `--delta`: Lossy compression delta (required for lossy modes).
- `--mode`: Bitcomp mode: lossless, lossy-signed, or lossy-unsigned. Lossy modes require --delta. Default: lossless.
- `-t` (`--type`): Bitcomp data type. Must be an integral type, float16, float32, or float64. Default: uchar.

### `bitcomp_cpu` options

- `--alg` (`--algorithm`): Bitcomp algorithm (usage: 0|1).
- `--delta`: Lossy compression delta (lossy mode).
- `--fp`: Floating point precision 16, 32 or 64 (lossy mode).
- `--lossy`: Enable lossy mode (usage: --lossy --fp 16|32|64 --delta d).
- `-f` (`--input_file`): Input file name.
- `-t` (`--type`): Data type (usage: [-t type]).
- `-x` (`--duplicate_data`): Input duplication factor (usage: [-x dup]).

### `cascaded` options

- `--cf` (`--fine_grained_encodings`): Fine-grained encodings: none or comma-separated delta,rle,for. Default: delta,rle.
- `--cl` (`--level`): Asymmetric compression level (0-255); currently ignored by symmetric mode. Default: 3.
- `--cm` (`--mode`): Compression mode: asymmetric or symmetric. Default: asymmetric.
- `-t` (`--type`): Cascaded data type. Must be one of (u)char, (u)short, (u)int, or (u)longlong. Default: uint.

### `crc32` options

- `-o` (`--output`): Output CSV filename (default: crc32_perf.csv).

### `deflate` options

- `--alg` (`--algorithm`): Deflate algorithm to use (0-5). Default: 1.

### `gdeflate` options

- `--alg` (`--algorithm`): Gdeflate algorithm to use (0-5). Default: 1.

### `gzip` options

- `--alg` (`--algorithm`): Gzip compression algorithm to use (0-5). Default: 1.
- `--da` (`--decompress-algorithm`): Gzip decompression algorithm: 0=naive, 1=lookahead. Default: 0.

### `gzip_streaming` options

- `--alg` (`--algorithm`): Deflate algorithm to use (0-5). Default: 1.
- `-f` (`--input_file`): The input file to compress/decompress.
- `-m` (`--mode`): IO mode: 'disk' (stream from/to on-disk fstreams; output goes to a temp location) or 'memory' (stream from/to in-memory stringstreams). Default: memory.

### `lz4` options

- `--bs` (`--bitshuffle`): Bitshuffle mode (0, 1, or 2). Default: 0.
- `-t` (`--type`): LZ4 data type. Must be one of (u)char, (u)short, (u)int, or bits. Default: char.
