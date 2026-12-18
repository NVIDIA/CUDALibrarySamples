---
name: nvcomp-perf-results
description: "How to query and interpret the nvCOMP performance results (one folder per nvCOMP version: a README.md plus one CSV per GPU and one for the CPU benchmarks). Use when answering questions about nvCOMP compression ratio, compression/decompression throughput, GPU or CPU comparisons, or differences between nvCOMP versions."
---

# nvCOMP performance results

## Required argument: results folder path

Invoke with the path to the results folder of one nvCOMP version, e.g. `/nvcomp-perf-results /path/to/nvcomp_v6.1_perf`. A cross-version comparison needs one folder path per version, e.g. `/nvcomp-perf-results /path/to/nvcomp_v6.1_perf /path/to/nvcomp_v6.0_perf`

- If no path is given, it is not a folder, or the folder has no `README.md` or no `nvcomp_*_perf_*.csv` files, **stop and complain**: say that the results folder of an nvCOMP version is required and ask for it. Do not guess a path or search the filesystem.
- Answer only from the folder(s) given plus `<results folder>/../dataset_reference.md` (descriptions of the benchmark input files; resolve it from the folder argument, not from this skill's location). If it is missing, say so and answer without dataset descriptions. Do not use raw logs, parser scripts or benchmark binaries. If the results lack the answer, say so.
- A configuration without a row is not in the results: do not infer a value for it.

## Files

- `README.md`: version, caveats, column dictionary, notes on the Systems file and the **Option glossary** (per binary: long name, meaning, default). Read it first.
- `nvcomp_<version>_perf_Systems.csv`: one row per system (CPU, GPU, SM count, clocks, memory, driver, `run: ...` configuration, whole-run monitoring averages). `results_file` names the system's GPU CSV; `gpu_name` matches the GPU CSVs.
- `nvcomp_<version>_perf_<GPU>.csv`: one row per GPU benchmark invocation.
- `nvcomp_<version>_perf_CPU_Benchmarks.csv`: CPU-only benchmarks, same columns as the GPU files (with `system_gpu_name` instead of `gpu_name`, the GPU of the machine that ran them) plus host-CPU columns.

For cross-GPU questions, concatenate all `nvcomp_*_perf_*.csv` except the CPU and Systems files (example at the end). Read the Systems file as its own CSV, and the glossary from `README.md` as text.

## Rows and metrics

- Identity: `gpu_name`, `cpu_model`, `nvcomp_version`, `algorithm`, `binary`, `variant`. Configuration: `options_cmdline`, `dataset`, `chunk_size_bytes`, `datatype`.
- Results: `compression_ratio`, `compression_throughput_GBps`, `decompression_throughput_GBps`. CRC rows have no dataset and put per-buffer-size throughputs in `other_metrics`; do not use them as a stand-in for anything. 
- Measurement detail: `input_bytes`, `comp_time_ms`, `decomp_time_ms`, `*_noise_pct`, `*_samples`.
- Compression Ratio = uncompressed / compressed size, higher is better. Repeated executions of the exact same compression configuration are **not guaranteed to produce bit-identical results**, so the attainable compression ratio can vary slightly from run to run, depending on the algorithm. Treat small differences in ratio between otherwise matching rows (for example on different GPUs) as run-to-run or GPU-to-GPU variation rather than a configuration mismatch; check `options_cmdline` first to rule out a real difference in options.
- nvCOMP accepts chunked data for coarse parallelism. `chunk_size_bytes` is the chunk size used for a row.
- Throughputs are decimal GB/s (1e9 bytes) of **uncompressed** data (GPU time; CPU time in the CPU file).
- Times are means over `*_samples` samples;
- `*_noise_pct` is noise inside one measurement, not a spread across runs. Do not report differences smaller than a few times the noise as real.

## Selecting and comparing rows

1. Filter by `algorithm`, then `binary` (a name may map to several binaries, e.g. bitcomp has `benchmark_bitcomp_chunked` and, in v5.3 only, `benchmark_bitcomp_lossy`; CRC is `benchmark_crc32` in v5.3 and v6.0 and `benchmark_crc` from v6.1 onwards), `dataset` (explained in `dataset_reference.md`) and `chunk_size_bytes`.
2. **Always decode `options_cmdline` with the glossary before comparing.** Rows can share algorithm, dataset and chunk size and differ only in an option (`--db`, `-n`, `-s`, `--alg`, ...). Never average them.
3. To compare GPUs or versions, match on binary, dataset, chunk size and `options_cmdline` **ignoring the `--csv` file name and the `-x` factor**. Do not report "no matching rows" because `-x` differs.
4. Meanings are binary- and version-specific: never guess, read the glossary.

## Options that need care

- **`--db`** (decompress backend: 1 = hardware decompression engine, 2 = CUDA; 0 default backend). It appears only on GPUs with a hardware decompression engine (DE) (`run: hw_decompression_engine_available` in the Systems CSV; do not assume), and only for deflate, gzip (`--da 0`), lz4 and snappy, which then have one row per backend. gdeflate, zstd, ANS, Bitcomp, Cascaded never take it. For gzip, `--da 1` takes precendence over `--db 1` and always runs the lookahead decompression algorithm. Non-DE GPUs have one row per configuration with no `--db` (plain CUDA). A missing `--db` is not missing data. To compare a DE GPU with a non-DE GPU, use the DE GPU's CUDA rows (`--db 2` plus rows without `--db`). Never average backends.
- `-n` (ANS states-per-lane), `--cm`/`--cl`/`--cf` (Cascaded), `--alg`, `--da`: see the glossary.
- CRC (`benchmark_crc`, v6.1): `-a Width=CRC32` or `-a Width=CRC64` selects the checksum width; one row per width on each GPU.
- Throttling: `--throttle-threshold` is the GPU throttle threshold as a percentage of the default clock (0 disables detection); the values used are in the Systems CSV.

## Version differences

- Bitcomp lossless datatypes: v5.3 `-t ulonglong/uint/ushort` = v6.x `float64/float32/float16`. Lossy: v5.3 `benchmark_bitcomp_lossy --fp N --delta d` = v6.x `benchmark_bitcomp_chunked --mode lossy-signed --delta d`.
- **v5.3 to v6.x, ANS:** v5.3 rows have no `-n`; v6.x rows use `-n 1` or `-n 2`. The results do not establish that a v6.x `-n` row is equivalent to a v5.3 row, so **do not map any v6.x ANS row to a v5.3 ANS row**; report them as unmatched and keep `-n` values separate.
- **v5.3 to v6.x, Cascaded:** v6.x rows add `--cm asymmetric|symmetric`, `--cl` (asymmetric rows only) and `--cf`; the results do not say which corresponds to a v5.3 row, so **do not map any v6.x Cascaded row to a v5.3 row**. Keep `symmetric` and `asymmetric` separate.
- Otherwise compare only rows that match under "Selecting and comparing rows", and say which rows are unmatched. Do not assume two differently named binaries or options are equivalent unless this skill or the README says so.
- The set of GPUs, GPU names and drivers differs between versions. Take them from each version's Systems CSV, do not present a different GPU as the same one, and state driver differences in any cross-GPU or cross-version comparison.

## CPU benchmarks

- `benchmark_bitcomp_cpu` rows measure the host CPU, not the GPU. Compare using `cpu_model`, `cpu_base_clock_mhz`, `cpu_turbo_clock_mhz`, `cpu_threads` (Grace has no published clocks). The same `cpu_model` can appear on several systems.
- **CPU results are very noisy:** each row is a single run on one machine, so variance between runs and machines can exceed `*_noise_pct`. Do not claim a CPU difference between systems or versions from the numbers alone. Always caveat CPU comparisons as unconfirmed and say a same-node repeat run would be needed. This warning does not apply to GPU results.

## "My dataset is X, how would it perform?"

Answer by finding the closest benchmark files and reporting their results as an estimate. `dataset_reference.md` describes each file.

1. **Characterise the data:** element type and width, structure, domain, rough size; also GPU, chunk size, version and whether lossy is acceptable. If a missing detail would change the answer (e.g. float versus integer, lossy or not), ask one short question; otherwise state your assumption.
2. **Pick the closest 1 to 3 files** (table below, confirmed in `dataset_reference.md`). Match structure and element type first, domain second. Say how close each is (close, partial, weak) and what differs.
3. **Check which algorithms have rows for those files in the CSVs.** Report only algorithms with rows. If a file has a single algorithm, say only that one was benchmarked on that kind of data and do not call it the best; consider a wider-coverage file as a labelled weaker match.
4. **Pull the rows** for the user's GPU, chunk size and version, then apply the Recommendations rules.

| User's data | Closest benchmark files (`dataset` column) |
|---|---|
| English or other natural-language text | `dickens`, `webster`, `reymont` |
| Source code | `samba` |
| XML, HTML, markup | `xml`, `webster` |
| Compiled programs, libraries | `mozilla`, `ooffice` |
| Database records | `nci` (text), `osdb` (binary) |
| 16-bit medical or scientific images | `mr`, `x-ray` |
| Binary numeric table | `sao` |
| Mixed general-purpose data | `silesia.tar` |
| DNA sequencing reads (FASTQ) | `HG002-NA24385-pFDA_S2_L002_R1_001_6M_reads_trunctated_507MiB.fastq` |
| Database columns: 32-bit ints, 64-bit ints, decimals | `integer.bin`, `bigint.bin`, `decimal32.bin` |
| Database columns: doubles, strings, booleans | `double.bin`, `varchar.bin`, `bool.bin` |
| Parquet or ORC column files (Spark) | `tpcds_1.bin` to `tpcds_5.bin` |
| Floating-point simulation fields (FP16, FP32, FP64) | `T-98x1200x1200.f16`, `T-98x1200x1200.f32`, `xgc.3d.08100.bp_iden_20694x512_double` |
| AI weights, KV cache, optimizer state (BF16) | `deepseek-v3-4layers_lm_head_prefix_bf16_200mib.bin`, `kvcache_key_bf16_4096_16_4_128.pt`, `qwen2.5-0.5b_momentum_variance_bf16.bin`, `hf-001-example.bin` |
| AI weights (FP8) | `backbone.layers.1.mixer.experts.54.up_proj.weight.bin` |
| Raw 16-bit detector images | `bslz4_2048_raw_images_96x96_ushort.bin` |
| 3D graphics geometry assets | `geometrycache.tar` |

Terms: "raw" means headerless numbers; "tar" is an archive of many files. For other format terms use `dataset_reference.md`.

Rules for the answer:
- **An estimate, not a prediction.** Say "on similar benchmark data, X reached ...". Never promise the user's ratio.
- If two close files disagree (e.g. `dickens` and `webster`), show both. Name each match and its gap.
- Where `dataset_reference.md` records no origin or format for a file (or part of it), say so; do not fill the gap. Describe files only as the reference does.
- **File caveats:** `T-98x1200x1200.f16` is described in the reference as synthetic and possibly not realistic, so treat its ratios as not representative of real FP16 data and prefer `.f32`. `double.bin` ran with Cascaded, which has no floating-point mode, so its ratios say nothing about float-aware algorithms. Public BI files use only the first values of each column and may flatter sorted or clustered columns.
- **Input duplication:** nearly every file was cloned with `-x` (defined in the glossary) to be large enough to measure; the factor is in `options_cmdline` and changes `input_bytes` (ratios at different factors differ only slightly). Never write `-x` bare; spell it out, e.g. "the input was cloned 8 times (`-x 8`, the duplicate_data option)". L40, L40S and A10 ran with a smaller target input (`run: min_input_bytes` 1,000,000,000 instead of 2,000,000,000), so their factors are about half. Mention this in any comparison involving them, and when the user's data is much smaller or larger than `input_bytes`.
- Report lossy results (Bitcomp lossy, `--delta`) only if the user accepts error, with the bound from `options_cmdline`.
- If no file is a reasonable match, say so and give the nearest weak match labelled as such, or say no estimate can be given.

Answer shape: "Your data is [type]. The closest files are [A] ([why]) and [B] ([gap]). On [GPU] at [chunk] in [version], the top candidates were: [the four lists]. These are estimates from similar data: [caveats]. Which to pick when: [ratio-bound versus speed-bound]."

## Recommendations: top-three lists

For "which algorithm/option set should I use" or open-ended questions, never give a single winner. Present these four lists in this order, each introduced by its exact sentence, ranked highest first. The pool is the candidates (different algorithms, or the same algorithm with materially different options such as `--alg` or `-n`) on the closest-match files for the stated GPU, version and chunk size. If the user stated a priority, show its list first, but give all four.

1. "**These are the top three candidates based on compression ratio:**"
2. "**These are the top three candidates based on compression throughput:**"
3. "**These are the top three candidates based on decompression throughput:**" Use CUDA rows only (`--db 2` rows plus rows without `--db`, never `--db 1`).
4. "**These are the top three candidates based on hardware decompression engine throughput:**" (`--db 1` rows). Include only if the GPU has an engine and `--db 1` rows exist for the pool; otherwise write one line saying it is not available and why.

For every candidate give ratio, compression GB/s and decompression GB/s side by side, with `options_cmdline`. A candidate may appear in several lists. If a list has fewer than three candidates, show what exists and say so.

- **Hardware engine separately:** wherever decompression throughput is shown, report the engine figure (`HW engine, --db 1`) next to the CUDA figure for every candidate that has both. Say plainly when the GPU has no engine or a candidate has no `--db 1` rows; do not infer what the engine would do.
- **Weaker matches** never go into the four lists; show them in a separate labelled section with the same headings.
- **Do not silently exclude candidates** (an impractical one still belongs in the list, with its cost flagged). State any exclusion rule explicitly. Do not count one algorithm twice for nuisance options (`--csv` name, `-x`).
- **No overlap:** if candidates in a list were measured on different files (e.g. Snappy only on `tpcds_1` to `tpcds_3`, Zstd only on `tpcds_4` and `tpcds_5`), say the comparison is not like-for-like and the ordering cannot be attributed to the algorithms; show per-file ranges where possible, and say which candidates share a file.
- Pros and cons are optional: give one only when the numbers or data show it (e.g. highest ratio but slow compression; needs a hardware engine; gap within noise). Do not invent one.
- After the lists, name candidates near the top of several lists and those that win one list at a large cost in another. End with a short "which to pick when" line, not a single mandated winner.
- Exception: a single, fully specified lookup (one algorithm, dataset, chunk size and options) gets just that answer.

## Answering checklist

- State the GPU(s), version(s), algorithm, dataset, chunk size and options used; quote units (GB/s; ratio is unitless).
- Say so when a requested configuration has no row.
- Hardware context (SM count, memory bandwidth, clocks, driver, CPU) comes from the Systems CSV; its whole-run averages are monitoring averages over the entire run, not per benchmark.
- **Report only sourced claims.** Every statement and figure must come from the results folder or `dataset_reference.md`. No outside knowledge, no explanations of why a number is high or low, no predictions of unmeasured behaviour, and no hedged outside facts ("typically", "usually", "should", "likely", "consistent with"). If the sources are silent, say "not covered by these results".
- For any CPU result, include the noise warning above.

## Example

Plain CSV; use Python's standard `csv` module and convert values with `float()` / `int()`.

```python
import csv, glob, os
folder = "nvcomp_v6.1_perf"   # the results folder given as the argument
load = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))
files = sorted(glob.glob(os.path.join(folder, "nvcomp_*_perf_*.csv")))
rows = [r for f in files if not f.endswith(("_CPU_Benchmarks.csv", "_Systems.csv")) for r in load(f)]
systems = load(glob.glob(os.path.join(folder, "nvcomp_*_perf_Systems.csv"))[0])
q = [r for r in rows if r["algorithm"] == "snappy" and r["dataset"] == "dickens" and r["chunk_size_bytes"] == "65536"]
for r in sorted(q, key=lambda r: float(r["compression_throughput_GBps"] or 0), reverse=True):
    print(r["gpu_name"], r["options_cmdline"], r["compression_ratio"],
          r["compression_throughput_GBps"], r["decompression_throughput_GBps"])
```
