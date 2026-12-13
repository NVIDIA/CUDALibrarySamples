---
name: nvcomp-perf-results
description: "How to query and interpret the nvCOMP performance results (one folder per nvCOMP version: a README.md plus one CSV per GPU and one for the CPU benchmarks). Use when answering questions about nvCOMP compression ratio, compression/decompression throughput, GPU or CPU comparisons, or differences between nvCOMP versions."
---

# nvCOMP performance results

## Required argument: results folder path

This skill must be invoked with the path to the results folder of one nvCOMP version as its argument, e.g. `/nvcomp-perf-results /path/to/nvcomp_v6.0_perf`. A comparison across versions needs one folder path per version.

- If no path is given, or the path is not a folder, or the folder has no `README.md` or no `nvcomp_*_perf_*.csv` files, **stop and complain**: tell the user that the results folder of an nvCOMP version is required and ask for it. Do not continue, and do not guess a path or search the filesystem for one.
- Answer only from the folder(s) given, plus `dataset_reference.md`, the description of the benchmark input files, located at `<results folder>/../dataset_reference.md` (the parent directory of the results folder, next to it; resolve the path from the results folder argument, not from the location of this skill file). If that file is missing, say so and answer without dataset descriptions rather than searching elsewhere for it. Do not go to raw logs, parser scripts or benchmark binaries to answer a question. If the results lack the answer, say so rather than digging elsewhere.

Each folder (`nvcomp_<version>_perf/`) holds every successful benchmark run of one nvCOMP release. Only successful runs are present; a configuration that is absent was not published, so do not infer a value for it.

## Files in a results folder

| File | Contents |
|---|---|
| `README.md` | Version, file list, caveats, column dictionary, notes on the Systems file, and the **Option glossary** (as text). Read it first. |
| `nvcomp_<version>_perf_Systems.csv` | One row per GPU/system: CPU model and clocks, memory, OS, GPU chip, SM count, clocks, memory, driver, run configuration (`run: ...` columns), whole-run monitoring averages (`whole-run avg: ...` columns). `results_file` is the name of that system's GPU CSV file; `gpu_name` matches the `gpu_name` column of the GPU CSV files. |
| Option glossary (in `README.md`) | Common options first, then per-binary options: long name, meaning from that binary's own `--help`, default, which binaries it applies to. |
| `nvcomp_<version>_perf_CPU_Benchmarks.csv` | All CPU-only benchmarks (`benchmark_*_cpu`) from every system, led by host-CPU columns. `system_gpu_name` is the GPU in the machine that ran it; the benchmark itself used the host CPU. |
| `nvcomp_<version>_perf_<GPU>.csv` (one per GPU) | One row per GPU benchmark invocation. Flat table, header in row 1. |

Load every `nvcomp_*_perf_*.csv` except the CPU and Systems ones and concatenate them for cross-GPU questions (see the example at the end). Read the Systems file as its own CSV, and the glossary from `README.md` as text.

## Row columns (GPU CSV files; the CPU_Benchmarks CSV has the same plus host-CPU columns)

- Identity: `gpu_name`, `cpu_model`, `nvcomp_version`, `algorithm`, `binary`, `variant`.
- Configuration: `options_cmdline` (exact options, reproducible; look up flag meanings in the Option glossary in `README.md`), `dataset`, `chunk_size_bytes`, `datatype`.
- Results: `compression_ratio`, `compression_throughput_GBps`, `decompression_throughput_GBps`; CRC32 rows put their per-buffer-size throughputs in `other_metrics` instead.
- Measurement detail: `input_bytes`, `comp_time_ms`, `decomp_time_ms`, `*_noise_pct`, `*_samples`.

## Metric definitions

- `compression_ratio` = uncompressed size / compressed size. Higher is better. Repeated executions of the exact same compression configuration are **not guaranteed to produce bit-identical results**, so the attainable compression ratio can vary slightly from run to run, depending on the algorithm. Treat small differences in ratio between otherwise matching rows (for example on different GPUs) as run-to-run or GPU-to-GPU variation rather than a configuration mismatch; check `options_cmdline` first to rule out a real difference in options.
- nvCOMP accepts chunked data for coarse parallelism. `chunk_size_bytes` is the chunk size used for a row.
- Throughputs are decimal GB/s (1e9 bytes) of **uncompressed** data: `input_bytes / time`. GPU CSV files use GPU time; the CPU_Benchmarks CSV uses CPU time.
- Times are means over `*_samples` samples; `*_noise_pct` is the relative noise inside that one measurement. It is not a spread across repeated runs, so do not report differences smaller than a few times the noise as real.

## How to select the right rows

1. Filter by `algorithm`, then `binary` (a name may map to several binaries, e.g. bitcomp has `benchmark_bitcomp_chunked` and, in v5.3 only, `benchmark_bitcomp_lossy`).
2. Filter by `dataset` (file name; `dataset_reference.md` explains what each one is) and `chunk_size_bytes`.
3. **Always check `options_cmdline` (decoded via the Option glossary) before comparing rows.** Several rows can share algorithm, dataset and chunk size and differ only in an option such as `decompress_backend` (`--db`), `states-per-lane` (`-n`), `max-sub-chunk-count` (`-s`) or `algorithm` (`--alg`). Averaging them together mixes different configurations.
4. For cross-version comparisons, match on binary, dataset, chunk size and the option set, using the mappings below.

## Option meanings that matter (full list in the Option glossary in `README.md`)

Meanings are binary- and version-specific. Never guess; read the glossary entry.

- `-f` input file; `-p` chunk size in bytes; `-t` element datatype; `-x` duplicate_data: clones the input by this scale factor (1 = none) so the input is large enough to measure; it changes `input_bytes`, not the ratio.
- `--db` / `--decompress_backend`: 0 = best available (hardware engine if present, else CUDA), 1 = hardware decompression engine (HW), 2 = CUDA kernels. HW availability per GPU is in the `run: hw_decompression_engine_available` column of the Systems CSV.
- **`--db` is only used on GPUs with a hardware decompression engine (DE).** On DE GPUs `--db` is always present for **deflate, gzip (`--da 0`), lz4 and snappy**, so the same algorithm/dataset/chunk size appears in several rows, one per backend (`--db 1` and `--db 2`; `--db 0` does not appear in any row). It is never present for gdeflate, zstd, ANS, Bitcomp, Cascaded or gzip with `--da 1` (the lookahead decoder): those are CUDA-only and have one row per configuration even on DE GPUs. Non-DE GPUs have no `--db` in `options_cmdline` and only one row per configuration, which is plain CUDA decompression. So a missing `--db` is not missing data, and the rows are not directly comparable one-to-one across the two kinds of GPU. To compare a DE GPU with a non-DE GPU, use the DE GPU's CUDA rows (the `--db 2` rows plus the rows with no `--db`) against the non-DE GPU's rows. Do not average the backends together. The engine's own throughput is always reported separately (see the hardware decompression engine rule in the Recommendations section). Check which GPUs have a DE in the `run: hw_decompression_engine_available` column of the Systems CSV rather than assuming.
- `--alg`: algorithm variant inside the codec (e.g. Bitcomp 0/1, gzip/deflate 0–5); `--da` gzip decompression algorithm (0 naive, 1 lookahead).
- ANS (`benchmark_ans_chunked`): `-n` states-per-lane (0 auto, 1, 2) exists in v6.0 only, not v5.3; `-s` max sub-chunk count.
- Common benchmark options on every row: `--min-samples`, `--timeout`, `--throttle-threshold` (GPU clocks below this percentage of the default clock invalidate a sample); the values used are in the Systems CSV (`run: ...` columns).

## Version differences to account for

- Bitcomp lossless datatypes: v5.3 uses integer names (`-t ulonglong/uint/ushort`), v6.0 uses float names (`float64/float32/float16`) for the corresponding widths.
- Bitcomp lossy: v5.3 `benchmark_bitcomp_lossy --fp N --delta d` corresponds to v6.0 `benchmark_bitcomp_chunked --mode lossy-signed --delta d`.
- v6.0 adds the ANS `-n` option and `benchmark_gzip_streaming`; v5.3 has `benchmark_bitcomp_lossy`.
- ANS `-n`: v5.3 rows have no `-n`; v6.0 rows use only `-n 1` and `-n 2` (never `-n 0`, auto). The stream format for ANS changed between v5.3 and v6.0, so `-n 1` from v6.0 does not directly map to no `-n` in v5.3. Therefore, **do not map any v6.0 `-n` row to a v5.3 ANS row**. Report v5.3 ANS rows and v6.0 ANS rows as unmatched, and show the `-n 1` and `-n 2` rows as separate configurations. Never average them.
- Cascaded: v6.0 rows carry `--cm asymmetric|symmetric`, `--cl` (asymmetric rows only) and `--cf delta,rle,for` (the glossary default is `delta,rle`), which doubles the number of Cascaded benchmarks relative to v5.3, whose rows have none of these options. The data does not establish which v6.0 mode or `--cf` setting corresponds to a v5.3 Cascaded row, so **do not map any v6.0 Cascaded row to a v5.3 row**. Report them as unmatched, and keep `symmetric` and `asymmetric` rows separate; never mix or average them.
- Not every configuration exists in both versions. Compare only rows that match after mapping, and say which ones were unmatched.

## CPU benchmarks

- The CPU_Benchmarks CSV contains `benchmark_bitcomp_cpu` rows (32 per system). They measure host-CPU compression/decompression, so they depend on the host CPU, not the GPU.
- Compare CPU results using `cpu_model`, `cpu_base_clock_mhz`, `cpu_turbo_clock_mhz`, `cpu_threads`. Grace CPUs have no published base/turbo clock (blank).
- Different systems with the same `cpu_model` are separate machines, so small differences between them are not caused by the CPU model.
- **Warning: CPU results are very noisy.** Treat CPU throughputs as indicative only. Each row is a single run on a shared, uncontrolled host, so the variance between runs and machines can be much larger than the in-run `*_noise_pct` suggests (that value covers only one measurement). Do not claim a CPU difference between systems or nvCOMP versions as real from the numbers alone. Always caveat CPU comparisons as unconfirmed, and say a same-node repeat run would be needed to confirm them. GPU results do not carry this warning.

## "My dataset is X, how would it perform with nvCOMP?"

The results folders only contain results for the benchmark input files, so a question about the user's own data is answered by finding the closest benchmark files and reporting their results as an estimate. `dataset_reference.md` describes each benchmark file (what it contains, its format, its domain, where it comes from); read it for this. It holds descriptions only. Everything about how to use it is here.

### About `dataset_reference.md`

`dataset_reference.md` describes the 35 input files used in the nvCOMP v5.3 and v6.0 performance benchmarks:
what each file contains, how the data is stored, which field it comes from, and where it came from. It
describes the data only. Each file is listed under the name used in the `dataset` column of the
benchmark results.

Notes on wording:
- Sizes are in bytes.

#### Data format terms

- **FP8, FP16, BF16, FP32, FP64**: floating-point numbers stored in 8, 16, 16, 32 and 64 bits. BF16
  ("brain float") has the same number range as FP32 but fewer digits of precision and is common in AI
  models. FP8 here is the E4M3 layout (4 exponent bits, 3 mantissa bits).
- **Tensor**: an array of numbers with several dimensions, as used in AI models.
- **Raw (headerless)**: the file is just the numbers back to back, with no header or metadata.
- **tar**: an archive that packs many files into one file.

### Procedure

1. **Characterise the user's data.** Note the element type and width (text bytes, 8/16/32/64-bit integers, FP8/BF16/FP16/FP32/FP64, strings, booleans), the structure (text, table columns, images, tensors, archives of small files), the domain, and the rough size. Also note the GPU, chunk size and nvCOMP version if given, and whether a lossy mode is acceptable. If a missing detail would change the answer (for example float versus integer, or lossy allowed or not), ask one short question; otherwise state your assumption and go on.
2. **Pick the closest 1 to 3 benchmark files.** Use the table below, then confirm in `dataset_reference.md`. Match on structure and element type first, domain second. Say how close each match is (close, partial, weak) and what differs.
3. **Check which algorithms were run on those files** (coverage table below). Only algorithms with rows can be reported. Do not guess a result for an algorithm that was not run on that file.
4. **Pull the rows** from the CSV files for those files at the user's GPU, chunk size and version, then apply the top-3 rule in the Recommendations section.
5. **Answer as an estimate**, with the closest files named, the numbers per candidate algorithm, and the caveats that apply.

### Which benchmark file to use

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

### Which algorithms have rows for which files (both versions unless noted)

| Benchmark files | Algorithms with rows |
|---|---|
| The 12 single Silesia files (`dickens`, `mozilla`, `mr`, `nci`, `ooffice`, `osdb`, `reymont`, `samba`, `sao`, `webster`, `xml`, `x-ray`) | ANS, deflate, gdeflate, gzip, LZ4, Snappy, Zstd. `mr` and `x-ray` also have Cascaded. |
| `silesia.tar` | The same as above plus Cascaded; `benchmark_gzip_streaming` in v6.0 only. |
| FASTQ file | deflate, gdeflate, gzip |
| `integer.bin`, `bigint.bin`, `decimal32.bin`, `double.bin`, `varchar.bin`, `bool.bin` | Cascaded only |
| `tpcds_1.bin` to `tpcds_3.bin` | Snappy only |
| `tpcds_4.bin`, `tpcds_5.bin` | Zstd only |
| SDRBench files (`T-98x1200x1200.f16`, `.f32`, `xgc...double`) | Bitcomp, Bitcomp CPU; lossy Bitcomp in v5.3 (`benchmark_bitcomp_lossy`) and via `--mode lossy-signed` in v6.0; the `.f32` file also Cascaded |
| `geometrycache.tar` | Bitcomp, Bitcomp CPU, Cascaded; lossy Bitcomp in v5.3 (`benchmark_bitcomp_lossy`) and via `--mode lossy-signed` in v6.0 |
| `bslz4_2048_raw_images_96x96_ushort.bin` | LZ4 only |
| All AI-model files | ANS only |

If the user's data fits a file whose coverage is a single algorithm (for example Snappy only), say that only that algorithm was benchmarked on that kind of data, and do not present it as the best algorithm for it. Consider also giving results from another close file that has wider coverage (for example a Silesia text file for text-like data), labelled as a weaker match.

### Rules for the answer

- **It is an estimate, not a prediction.** Always say "on similar benchmark data, X reached ..." Never promise the user's ratio. Ratio depends on the actual values; throughput also depends on the GPU, chunk size, options and data size.
- **Report a range when matches disagree.** If two close files give different results (for example `dickens` and `webster` for text), show both rather than picking one.
- **Name the match and its gap.** Example: "closest is `mr` (16-bit MRI image); yours is a 12-bit CT slice stored in 16 bits, so expect similar behaviour but not equal ratios."
- **Missing information.** Where `dataset_reference.md` gives no origin or format for a file, that information is not recorded. Say so. In particular, do not claim an origin for the detector-image file or the TPC-DS files beyond what the reference states.
- **Caveats specific to certain files:**
  - `T-98x1200x1200.f16` is synthetic (converted from FP32), so its lossless ratios are better than real FP16 data would give. Prefer `T-98x1200x1200.f32` for real simulation data and mention the f16 file only as an upper bound.
  - `double.bin` was run with Cascaded, which has no floating-point mode, so its low ratios do not say how well a float-aware algorithm such as Bitcomp would do on database doubles.
  - The Public BI files use only the first values of each column, so results may flatter columns whose leading values are sorted or clustered.
  - Nearly every benchmark file was duplicated with `-x` to make the input large enough to measure, with a different factor per file (for example the 4.8 MiB FP8 file used `-x 401`, `bigint.bin` `-x 96`, `silesia.tar` `-x 10` or none). The factor also depends on the GPU: **L40, L40S and A10 were run with a smaller target input size (`run: min_input_bytes` = 1,000,000,000 instead of 2,000,000,000 in the Systems CSV), so their factors are roughly half** (for example the FP8 file `-x 201` instead of `-x 401`, `bigint.bin` `-x 48` instead of `-x 96`, `silesia.tar` `-x 5` instead of `-x 10`). Duplication leaves the ratio unchanged but means throughput was measured on a larger, repeated input, and on L40, L40S and A10 that input is smaller than on the other GPUs. The factor is in `options_cmdline`; mention it if the user's data is much smaller or larger than `input_bytes`. Never mention `-x` as a bare flag: always spell it out with its definition, for example "the input was cloned 8 times (`-x 8`, the duplicate_data option) so it was large enough to measure".
  - Lossy results (Bitcomp lossy, `--delta`) trade accuracy for ratio; only report them if the user accepts error, and give the error bound used (`options_cmdline`).
- **What the results cannot say.** They have no results for other data types or for algorithms that were not run. Say so when the user's data has no reasonable match, then give the nearest weak match, labelled as such, or say no estimate can be given.
- **CRC32 rows have no dataset.** Do not use them as a stand-in for anything.

### Example answer shape

"Your data is [type, format, domain]. The closest benchmark files are [A] ([why, how close]) and [B] ([why, how different]). On the GB300 at 64 KiB chunks in v6.0, the top candidates on those files were: [table of 3 algorithms with ratio, compression GB/s, decompression GB/s, options]. These are estimates from similar data, not a prediction for yours: [one or two relevant caveats]. Which to pick when: [ratio-bound versus speed-bound line]."

## Recommendations: give top-three lists by ratio and by throughput

When a question asks which algorithm, configuration or option set to use (or is open-ended, e.g. "what should I use for X data", "how does Y perform"), even if it does not say "best", do not answer with a single algorithm and configuration. A single winner hides the trade-offs that decide real choices.

- **Always present these four lists, in this order, each introduced by its sentence.** The pool is the candidates (different algorithm, or the same algorithm with a materially different option set such as `--alg` or `-n`) measured on the closest-match benchmark files, for the stated GPU, version and chunk size. Rank the candidates in each list by that list's criterion, highest first:
  1. "**These are the top three candidates based on compression ratio:**" (`compression_ratio`).
  2. "**These are the top three candidates based on compression throughput:**" (`compression_throughput_GBps`).
  3. "**These are the top three candidates based on decompression throughput:**" (`decompression_throughput_GBps`, using the CUDA rows on a GPU that has a hardware decompression engine, i.e. the `--db 2` rows plus the rows with no `--db` (gdeflate, zstd, ANS, Bitcomp, Cascaded, gzip `--da 1`; never `--db 1` rows); on a GPU without one, the only decompression rows).
  4. "**These are the top three candidates based on hardware decompression engine throughput:**" (`decompression_throughput_GBps` of the `--db 1` rows). Include this list only when the GPU has a hardware decompression engine and `--db 1` rows exist for the pool. Otherwise write one line in its place saying that it is not available and why (the GPU has no engine, or no `--db 1` rows exist for these files).
  Show the list for the user's stated priority first if they gave one, but always give all of them. The same candidate may appear in more than one list, with the same numbers. If a list has fewer than three candidates, show what exists and say so.
- Rows from a weaker-match dataset are never mixed into those four lists. If they are shown at all, put them in a separate section labelled as a weaker match, using the same list headings.
- In every list, for each of the three candidates give the numbers side by side: `compression_ratio`, `compression_throughput_GBps`, `decompression_throughput_GBps`, with `options_cmdline` so it can be reproduced.
- Pros and cons are optional. Give a short pro or con for a candidate only when the numbers or the data show one (e.g. highest ratio but slow compression; needs a hardware decompression engine; only in v6.0; noise high so the gap to the next candidate is not significant). Do not invent one to fill a slot; a candidate with only its numbers is fine, and the user can judge the trade-offs from them.
- Do not silently exclude candidates. A candidate that is impractical on one metric (e.g. highest ratio but ~1 GB/s compression) still belongs in the ratio list, with the cost flagged in its cons. If any row is left out of the pool for another reason (for example a weaker-match dataset or a different option set), state the exclusion rule explicitly in the answer. Rows from a weaker-match dataset go in a separate, labelled list, not mixed into the main ones.
- **Say so when there is no overlap.** If the candidates in a list were measured on different benchmark files (for example Snappy only on `tpcds_1` to `tpcds_3` and Zstd only on `tpcds_4` and `tpcds_5`), the comparison mixes the algorithm with the file. State this explicitly next to the list, say the ordering cannot be attributed to the algorithms alone, and where possible show the ranges per file instead of one number. Only a list whose candidates share at least one benchmark file (same GPU, chunk size and version) is a like-for-like comparison; say which candidates, if any, do share a file.
- **Always report hardware-engine decompression separately.** When the GPU has a hardware decompression engine and the rows have `--db 1`, report that decompression throughput as its own labelled figure (`HW engine, --db 1`) next to the CUDA figure (`CUDA`: the `--db 2` row, or the row with no `--db` for algorithms that do not take `--db`) for every candidate that has both. Do this in every answer that shows decompression throughput, even if the user did not ask about the engine. The engine has its own list (list 4 above). Report `--db 0` (best available) only as its own labelled figure if it is shown at all. Say plainly when the GPU has no engine, or when a candidate has no `--db 1` rows (for example algorithms that were not run with `--db`). Do not infer what the engine would do for such a candidate.
- Do not count the same algorithm twice for options that only differ in a nuisance setting (e.g. the `--csv` file name or the `-x` factor).
- After the three lists, name candidates that appear near the top of several lists (a good balance) and candidates that win one list only at a large cost in another. End with a short "which to pick when" line (e.g. ratio-bound storage vs throughput-bound pipeline), not a single mandated winner. If fewer than 3 candidates have rows, say so.
- Exception: if the user asks for one specific, fully specified lookup (a single algorithm, dataset, chunk size and options), answer just that.

## Answering questions: checklist

- State the GPU(s), version(s), algorithm, dataset, chunk size and relevant options you used.
- Quote units (GB/s, ratio is unitless).
- When comparing GPUs, use the same rows: match on `options_cmdline` **ignoring both the `--csv` file name and the `-x` duplication factor** (all other options, `dataset` and `chunk_size_bytes` must be equal). Do not report "no matching rows" just because `-x` differs. Whenever L40, L40S or A10 is part of the comparison, state that these GPUs measured throughput on smaller inputs (about half the duplication factor, see the `-x` note above) than the other GPUs, so the throughput difference is not purely a GPU difference. Report `*_noise_pct` if the difference is small.
- For hardware context (SM count, memory bandwidth, clocks, driver, CPU) use the Systems CSV; the whole-run averages there are monitoring averages over the entire run, not per benchmark.
- Say so when a requested configuration has no row.
- **Report only sourced claims.** Every statement must come from the results folder (CSV files, Systems CSV, `README.md`) or from `dataset_reference.md`, and the figures must be the ones in the rows. Do not add outside or general knowledge, guesses about why a number is high or low, or predictions of unmeasured behaviour (for example what a hardware engine "should" do, or what a file format "usually" contains). If something is not in the sources, say it is not covered instead of filling the gap. Do not state an outside fact and then hedge it (for example "Parquet files are typically already compressed, but the references do not say so"): if the sources are silent, leave it out or write "not covered by these results". Avoid "typically", "usually", "should", "likely", "consistent with" and similar wording for anything the sources do not state, and do not explain a number by a cause the sources do not give.
- Report hardware decompression engine throughput separately whenever it is available (see the Recommendations section).
- Describe a benchmark file only as `dataset_reference.md` does. Where the reference says something is not recorded, do not describe it (for example the column mix of a TPC-DS file) and do not compare it with the user's data on that point.
- When ranked candidates were measured on different benchmark files (no overlap), say the comparison is not like-for-like.
- For selection or open-ended questions, follow the top-3 rule in the Recommendations section.
- For any CPU_Benchmarks result, include the noise warning from the CPU benchmarks section.

## Example

The data is plain CSV; read it with Python's standard `csv` module (no extra packages needed). All values
are read as text, so convert numbers with `float()` / `int()` before comparing or sorting.

```python
import csv, glob, os
folder = "nvcomp_v6.0_perf"   # the results folder given as the argument

def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

files = sorted(glob.glob(os.path.join(folder, "nvcomp_*_perf_*.csv")))
gpu_files = [f for f in files if not f.endswith(("_CPU_Benchmarks.csv", "_Systems.csv"))]
rows = [r for f in gpu_files for r in load(f)]
systems = load(glob.glob(os.path.join(folder, "nvcomp_*_perf_Systems.csv"))[0])

q = [r for r in rows if r["algorithm"] == "snappy" and r["dataset"] == "dickens"
     and r["chunk_size_bytes"] == "65536"]
for r in sorted(q, key=lambda r: float(r["compression_throughput_GBps"] or 0), reverse=True):
    print(r["gpu_name"], r["options_cmdline"], r["compression_ratio"],
          r["compression_throughput_GBps"], r["decompression_throughput_GBps"])
```
