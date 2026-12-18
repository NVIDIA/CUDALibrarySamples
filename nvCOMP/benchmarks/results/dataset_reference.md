# Benchmark dataset reference

## Combined archives

### `silesia.tar`
- **What it is:** all 12 Silesia corpus files (listed below) in a single tar archive. 211,957,760 bytes.
- **Kind of data:** text, programs, images and databases mixed together.

### `geometrycache.tar`
- **What it is:** a tar archive holding a huge number of small files, 1,403,565,056 bytes (about 1.3 GiB)
  altogether. Each asset has four files with the same name and different extensions: `.adjacencyList`,
  `.index`, `.sphere` and `.vertex`. Individual files run from a few hundred bytes to a few KiB.
- **Kind of data:** binary 3D graphics data: vertex buffers, mesh connectivity and index lists, and
  bounding spheres.
- **Field:** 3D graphics and game-engine assets.
- **Where it comes from:** the on-disk geometry cache of NVIDIA Omniverse Kit rendering the Marbles RTX demo
  scene, shown in the GTC keynote in May 2020.

---

## The Silesia corpus (12 files)

S. Deorowicz at the University of Silesia assembled the corpus as a public set of 12 files meant to
represent typical computer data (https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia). The descriptions
below follow the corpus's own public documentation.

| File | Size | Kind of data | What it contains |
|---|---:|---|---|
| `dickens` | 10,192,446 | English text | Collected works of Charles Dickens, plain text. Literary prose. |
| `mozilla` | 51,220,480 | Programs (tar) | Executables and libraries from the Mozilla 1.0 release, built for Tru64 UNIX. Compiled machine code. |
| `mr` | 9,970,564 | Image | An MRI scan of a head: a 3D medical image with 16-bit values. |
| `nci` | 33,553,445 | Text database | The National Cancer Institute chemical database. Structured text records of chemical structures, very repetitive. |
| `ooffice` | 6,152,192 | Program | A Windows DLL from OpenOffice.org 1.01. Compiled x86 code. |
| `osdb` | 10,085,684 | Binary database | A sample MySQL database from the Open Source Database Benchmark. Fixed-width binary records. |
| `reymont` | 6,627,202 | PDF | Text of the book *Chłopi* by Władysław Reymont, as a PDF. |
| `samba` | 21,606,400 | Source code (tar) | Source code of Samba 2.2.3, code and text. |
| `sao` | 7,251,944 | Binary table | The SAO star catalogue: astronomical records (positions, brightness) in a fixed binary layout. |
| `webster` | 41,458,703 | Text with markup | The 1913 Webster's Unabridged Dictionary, in HTML-like markup. |
| `xml` | 5,345,280 | XML | A collection of XML files with a lot of repeated tags. |
| `x-ray` | 8,474,240 | Image | An X-ray of a child's hand, 16-bit pixels. |

---

## DNA sequencing data

### `HG002-NA24385-pFDA_S2_L002_R1_001_6M_reads_trunctated_507MiB.fastq`
- **What it is:** DNA sequencing reads in FASTQ format. 528,725,454 bytes, about 504 MiB even though the
  name says 507 MiB.
- **Kind of data:** FASTQ text. Every read takes four lines: an identifier, the bases (A, C, G, T, N), a `+`
  line and a quality string. Reads are 148 bases long (checked on 100,000 of them). Identifiers like
  `@HISEQ1:22:H9UJNADXX:1:1101:...` show it was sequenced on an Illumina HiSeq. The quality strings are
  Phred+33 encoded.
- **Field:** genomics. HG002 (NA24385) is the Genome in a Bottle (GIAB) reference sample, the son of an
  Ashkenazi trio (https://www.nist.gov/programs-projects/genome-bottle). "pFDA" in the name stands for the
  precisionFDA Truth Challenge (https://precision.fda.gov/challenges/truth).
- **Where it comes from:** a truncated version of a benchmarking file provided for the precisionFDA Truth
  Challenge, for the HG002 (NA24385) genome.

---

## Detector images

### `bslz4_2048_raw_images_96x96_ushort.bin`
- **What it is:** 2,048 raw, uncompressed frames from a pixel detector. Each frame is 96 x 96 pixels of
  16-bit unsigned values, 18,432 bytes per frame and 37,748,736 bytes in all.
- **Kind of data:** real measured detector frames stored as 16-bit integers, in the layout used with the
  bitshuffle + LZ4 ("BSLZ4") format. Counts are low and Poisson-like: 0.45 per pixel on average, at most 19,
  and about 4,150 per frame. The average frame is a bright disk roughly 70 pixels across, with bands in it.

---

## Database columns from the Public BI Benchmark

The Public BI Benchmark, from CWI, is a public collection of real business-analytics data taken from
Tableau workbooks. It has 206 tables and about 989 million rows, from organisations such as real-estate
firms, government bodies and health payers.

Sources:
- The benchmark and the data: https://github.com/cwida/public_bi_benchmark (hosted by CWI, the Dutch national
  research institute for mathematics and computer science).
- The benchmark is based on a paper that analysed real Tableau workbooks: Adrian Vogelsgesang,
  Michael Haubenschild, Jan Finis, Alfons Kemper, Viktor Leis, Tobias Muehlbauer, Thomas Neumann and
  Manuel Then. "Get Real: How Benchmarks Fail to Represent the Real World." DBTest 2018.
  https://cs.cit.tum.de/fileadmin/w00cfj/dis/papers/getreal.pdf

Each file below holds a single data type. For each one, the first 1 MiB of non-null values was taken from
many randomly chosen columns of that type and the pieces were joined, up to 200 MiB.

| File | Size | How values are stored | Columns | Notes |
|---|---:|---|---:|---|
| `integer.bin` | 209,715,200 | 32-bit signed integers | 200 | 1 MiB per column. |
| `bigint.bin` | 20,971,520 | 64-bit signed integers | 20 | Small: only 20 columns of this type in the whole set had 1 MiB of data. |
| `decimal32.bin` | 209,715,200 | Decimal numbers as 32-bit integers with the decimal point removed (12.34 is stored as 1234) | 200 | The number of decimal places is not stored in the file. 125 of the 200 columns have 4 or fewer digits. |
| `double.bin` | 209,715,200 | 64-bit floating point | 200 | |
| `varchar.bin` | 209,713,716 | Text strings. Each column has all its characters first, then a list of 32-bit end positions (the "offsets") | 200 | About 124 MiB of characters and 76 MiB of offsets. Strings average 6.5 bytes. |
| `bool.bin` | 14,680,064 | One byte per value, 0 or 1 | 14 | Small: only 14 true/false columns qualified. |

- **Field:** analytics and business-intelligence tables (real estate, government spending, medical payments
  and similar).
- **Caveat:** only the first rows of each column were used, with missing values dropped, so sorted or
  clustered values at the start of a column are over-represented.
- **What the data looks like:** in `varchar.bin` the offsets are very regular and the characters are
  ordinary short text.

---

## Database column files from TPC-DS

Five files, `tpcds_1.bin` to `tpcds_5.bin`:

| File | Size |
|---|---:|
| `tpcds_1.bin` | 267,787,208 |
| `tpcds_2.bin` | 286,383,579 |
| `tpcds_3.bin` | 293,590,104 |
| `tpcds_4.bin` | 293,600,760 |
| `tpcds_5.bin` | 266,455,848 |

- **What they are:** uncompressed contents of column files (ORC or Parquet) that Spark wrote from the
  `catalog_sales` table of TPC-DS, the standard decision-support benchmark (a retail-sales style schema).
- **Kind of data:** binary, organised by column.
- **Where they come from:** the `catalog_sales` table at scale factor 3000 (3 TB). All five are from a single
  date partition, `cs_sold_date_sk=2451798` (2000-09-10), written by Spark task `part-00794`.

---

## Floating-point science data (SDRBench)

These files come from SDRBench, a public set of scientific datasets for testing data-reduction methods
(https://sdrbench.github.io/). Its authors ask that published results cite:

> Kai Zhao, Sheng Di, Xin Liang, Sihuan Li, Dingwen Tao, Julie Bessac, Zizhong Chen, and Franck
> Cappello. "SDRBench: Scientific Data Reduction Benchmark for Lossy Compressors." 2020 IEEE
> International Conference on Big Data (Big Data), 2020. DOI: 10.1109/BigData50022.2020.9378449.
> Preprint: https://arxiv.org/abs/2101.03201

| File | Size | Values | Format | What it is |
|---|---:|---:|---|---|
| `T-98x1200x1200.f32` | 209,715,200 | 52,428,800 | FP32 | The last ~200 MiB of the temperature field from the SCALE climate simulation, a 3D grid of 98 x 1200 x 1200 points. Values range from 181.9 to 230.6 (mean 210.2), with 2,139,320 distinct values. |
| `T-98x1200x1200.f16` | 282,240,000 | 141,120,000 | FP16 | The whole ~538 MiB SCALE temperature file converted to FP16. Synthetic. The conversion throws away precision, leaving only 828 distinct values, so the data may not be realistic. |
| `xgc.3d.08100.bp_iden_20694x512_double` | 84,762,624 | 10,595,328 | FP64 | One time step of the ion-density field from XGC, a fusion (plasma) simulation. Values range from about -1.28e20 to 5.3e18, with 9,430,723 distinct values. A small file at about 81 MiB. |

- **Field:** weather and climate modelling (SCALE) and plasma physics (XGC).
- **What the data looks like:** typical HPC simulation output. The fields are smooth in space and the
  low-order digits are noisy.

---

## AI model data (BF16 and FP8)

Raw tensors from AI models, stored as plain numbers with no header. The exception is the `.pt` file, which
is a PyTorch file.

| File | Size | Format | What it is |
|---|---:|---|---|
| `kvcache_key_bf16_4096_16_4_128.pt` | 67,438,410 | BF16, PyTorch file | A KV-cache key tensor of shape [4096, 16, 4, 128]: sequence length, query heads, KV heads (grouped-query attention) and head size. 33,554,432 values. Meant to look like the KV cache that gets moved between servers in disaggregated LLM inference. |
| `deepseek-v3-4layers_lm_head_prefix_bf16_200mib.bin` | 209,715,200 | BF16, raw | The first 200 MiB of the `lm_head.weight` tensor (shape [129280, 7168]) from a public 4-layer BF16 version of DeepSeek-V3. 104,857,600 values. These are the output (vocabulary) weights of a large mixture-of-experts language model. |
| `qwen2.5-0.5b_momentum_variance_bf16.bin` | 734,002,844 | BF16, raw | AdamW optimizer state from a short fine-tuning run of Qwen2.5-0.5B on wikitext-2: all the momentum values first, then all the variance values. A random sample of each tensor, cut to about 700 MiB. 367,001,422 values. |
| `hf-001-example.bin` | 200,000,000 | BF16, raw | The first 200,000,000 bytes of the token embedding table (`backbone.embeddings.weight`) from NVIDIA's Nemotron 3 Nano 30B-A3B BF16 checkpoint on Hugging Face ([nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)). 100,000,000 values. |
| `backbone.layers.1.mixer.experts.54.up_proj.weight.bin` | 4,988,928 | FP8 (E4M3), raw | A mixture-of-experts up-projection weight (layer 1, expert 54), one byte per value. It comes from NVIDIA's Nemotron 3 Nano 30B-A3B FP8 checkpoint on Hugging Face ([nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8)). The model card calls the model a hybrid Mamba-2 / mixture-of-experts model. Only 4.8 MiB. |

- **Kinds of tensor:** the files cover model weights, KV cache and optimizer state, which are different
  kinds of tensor.

---

## Entries with no dataset

The checksum benchmarks (CRC32 and CRC64) have no benchmark input file. Both were done with synthetically generated datasets.
