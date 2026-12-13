# SIMD-Aware Relaxed Operator Fusion for Incremental Fusion

This repository holds the term project for Deep Learning Compilers (Fall 2026).
It extends [InkFuse](https://github.com/wagjamin/inkfuse), the research engine for Incremental Fusion [1].
The project changes what InkFuse's **Hybrid** backend compiles and when it compiles it:

- the compiled path uses a Relaxed Operator Fusion (ROF) plan with prefetching [2];
- predicates and small aggregations are lowered to AVX-512;
- a static cost model decides, before a query starts, which pipelines to compile and how many CPUs to reserve for the JIT compiler.

## Motivation

A query engine can turn a plan into code in two ways, and each wins where the other loses.

- **Compiled (JIT) execution** [3] fuses a pipeline into one loop per query. Values stay in registers and nothing is interpreted. The cost is a compilation wait before execution, and a tuple-at-a-time loop cannot hide cache misses.
- **Vectorized execution** [4] calls precompiled primitives on vectors of tuples. Execution starts at once, and the primitive loops are simple enough to use SIMD and overlap memory accesses. The cost is materialization between primitives and interpretation overhead on every call.

InkFuse lowers operators to a *suboperator IR* and generates both kinds of code from it. Its **Hybrid** backend starts each pipeline in the vectorized interpreter and compiles the fused code of the same pipeline in the background. Once the code is ready, it measures both paths per morsel and runs the faster one.

The compiled path of Hybrid, however, is always a single fully fused loop. It therefore keeps the weaknesses of compiled code, which cause three losses:

1. **Cache misses stay exposed.** A probe into a hash table larger than the cache cannot be prefetched without a vector of tuples, and the fused loop has no such vector. ROF [2] cuts the pipeline in front of the probe to get one. InkFuse has a ROF backend, but Hybrid does not use it.
2. **No SIMD.** Filter branches, hash table calls and aggregation state updates keep the compiler from vectorizing the fused loop. Selective predicates stay branches. For example, fused Q6 at SF10 on one thread has 0.365 branch mispredictions per tuple, 7.6× more than the vectorized code.
3. **Compilation competes with execution for CPUs.** Every fragment's clang process starts with the query, on the CPUs the workers already use. Q1's compilation takes 99 ms without contention and 208 ms inside Hybrid. Much of the code is never used: at SF100 with the Step 2 plans (below), 62 of 160 JIT fragments become ready only after their pipeline has finished.

## Approach

The project adds three steps on top of Hybrid. Each step includes the previous one, and Step 3 is the final configuration. Every step is a new `ExecutionMode` or an option of one (`HybridROF`, `ROFSimd`, `HybridROFSimd`). The four existing backends (`Fused`, `Interpreted`, `ROF`, `Hybrid`) are unchanged.

| Step | What it does | Decision rule | `inkfuse_bench` backend |
|---|---|---|---|
| **Step 1**: Hybrid + ROF plan | The compiled path becomes a ROF plan. A probe is cut in front of the lookup: one JIT fragment hashes and prefetches a whole vector, the next one does the lookups. | **Probe cut rule**: cut only if the estimated hash table is larger than the last-level cache. | `hybrid_rof` |
| **Step 2**: SIMD split, SIMD aggregation | If a predicate follows the scan directly, the JIT fragment is cut after the filter. The first piece (predicate and filter) becomes a branch-free AVX-512 loop that compacts the qualifying rows. Hash aggregations with few groups are computed with AVX-512. | Cut after the filter only if the modeled gain exceeds 1 cycle per input row. Use SIMD aggregation if there are at most 8 estimated groups. | `hybrid_rof_simd_auto_fs_agg` |
| **Step 3**: fragment pruning, compile core limit | Pipelines whose code would not finish the query earlier are not compiled. k CPUs are reserved for clang, where k is the number of JIT fragments that remain. | Choose the set of compiled pipelines whose estimated query end time is the earliest. | `hybrid_rof_simd_auto_fs_agg_ccj_ex2` |

Step 1 alone does not speed up queries without joins. Step 2 removes their bottlenecks, but the AVX-512 code takes longer to compile, so inside Hybrid part of its gain is lost to late code. Step 3 removes that delay. Making the compiled path faster and getting its code ready in time have to be designed together.

### Static cost model

Every decision is made once, before the query starts. All four decisions have the same form: estimated row counts times unit costs measured on the machine, comparing two alternatives. None of the inputs look at the evaluated queries.

- **Table statistics**, collected once per relation after loading (14.7 s at SF100):
  - a run sample of 4096 rows,
  - a sample joined along foreign keys [7],
  - a HyperLogLog sketch per column [8].
- **Machine profile**, calibrated once per machine (8.5 minutes on the evaluation machine). A *generated* workload of 102 plans (238 pipelines) measures:
  - per-row costs of primitives,
  - costs of compiled code,
  - compilation times,
  - times of runtime tasks (hash table build and merge).
- **Plan structure**: kinds and counts of suboperators, the number of fragments, key widths.

A **plan estimator** evaluates each plan on the samples in 36–267 µs. It estimates rows, pass rates, groups and hash table sizes per operator.

The two cost models:

- **SIMD split (Step 2).** The gain of the cut, in cycles per input row, is `gain = max(0, S − H) − B`.
  - S is the cost of mispredicted predicate branches [6], which the cut removes.
  - H is the cost of store-to-load forwarding stalls in key packing, which stay after the cut.
  - B is the cost of the boundary buffer, which the cut adds.
- **Fragment pruning (Step 3).** Like adaptive execution [5], it weighs interpreting a pipeline against compiling it. Unlike adaptive execution, it decides before the query starts and counts the CPUs that compilation takes from the workers. For each pipeline, the model estimates:
  - the interpreted time I and the compiled time C, each as `max(work / workers, bytes / bandwidth)`,
  - the compile time T,
  - the fragment count f,
  - the runtime task time R.

  For each candidate set X, it replays the Hybrid execution with k = Σf reserved CPUs and takes the X with the earliest end. Compiling a pipeline speeds it up only after its code is ready, and it slows every other pipeline until compilation ends. The value of compiling one pipeline therefore depends on the others, which is why the model compares whole sets.

## Results

**Setup:**

| Item | Setting |
|---|---|
| Machine | AMD EPYC 9754 (Zen 4c, AVX-512, 16 MiB L3 per CCX) |
| CPUs and memory | 20 workers. Workers and clang are confined to CPUs 0–19 and NUMA node 0 by a cpuset. |
| JIT compiler | clang-14 `-O3 -march=native` |
| Workload | TPC-H Q1–Q22 at SF1, SF10, SF100 and SF300 |
| Measurement | The 7 configurations alternate within one process. Each value is the median end-to-end latency of 30 repetitions (SF1, SF10) or 10 repetitions (SF100, SF300), including estimation and decision time. |

Geometric means over the 22 queries:

| SF | Step 3 / Hybrid | Step 3 / best baseline | Queries where Step 3 beats the best baseline | Pipelines compiled (of 123) |
|---|---|---|---|---|
| 1 | 0.611 | 1.040 | 0 / 22 | 0 |
| 10 | 0.783 | 1.003 | 7 / 22 | 15 |
| 100 | **0.918** | **0.945** | **18 / 22** | 45 |
| 300 | 0.931 | 0.948 | 17 / 22 | 57 |

*Best baseline* is the fastest of the four existing backends, chosen per query.

- **Small data (SF1, SF10).** Compiling a pipeline takes about 100 ms, which is longer than most queries, so Interpreted is the fastest baseline. Hybrid is slower than Interpreted because clang competes with the workers for CPUs. Step 3 compiles little or nothing and comes within 4.0% (SF1) and 0.3% (SF10) of the best baseline, which is Interpreted for 22 and 20 of the queries.
- **Large data (SF100, SF300).** All three steps contribute. Geometric-mean speedups at SF100 / SF300:
  - Step 1 over Hybrid: 1.026 / 1.030. Join queries gain from prefetching, for example SF100 Q3 1.14×, Q5 1.13× and Q4 1.10×.
  - Step 2 over Step 1: 1.001 / 1.020.
  - Step 3 over Step 2: 1.061 / 1.022. At SF100, Step 3 recovers the SIMD gains that late code hid in Step 2 (Q1 1.27×, Q6 1.21×) and speeds up queries with many short pipelines (Q2 1.21×).

**Correctness.** The unit test suite (667 tests) passes. All seven execution modes (the four existing ones, `HybridROF`, `ROFSimd` and `HybridROFSimd`) produce the same results as DuckDB on all 22 queries at SF1, SF10 and SF100 (multiset comparison). The final configuration (Step 3), with the machine profile used for the measurements, was checked at SF1 and SF10.

**Limitations.**

- SIMD lowering covers only numeric, date and boolean comparisons (with AND/OR) directly after a scan. SIMD aggregation applies only to SUM/COUNT with at most 8 groups.
- The Q19 filter split, which moves the numeric conditions of Q19 in front of its string predicate, is a hand-written plan rewrite.
- Decisions are static: estimates are not corrected while the query runs.
- Runtime tasks (hash table build, aggregation merge) are unchanged. They dominate some queries, for example 74% of Q18 at SF100.
- With the measured profile, the SIMD split cuts Q15 and loses time: Step 2 is 0.956× as fast as Step 1 on Q15 at SF100.
- SF300 results were not compared against DuckDB.

## Repository layout

- `inkfuse/`: engine source. The `init` commit holds upstream InkFuse ([wagjamin/inkfuse](https://github.com/wagjamin/inkfuse) at `8b6b31b`), and the commits after it hold this project's changes. Their phase names map to the steps:
  - Phase 0: TPC-H Q1–Q22 and an upstream fix.
  - Phases 1, 3 and 4: measurement tools.
  - Phase 5: table statistics and the machine profile.
  - Phase 6: Step 1.
  - Phase 7: Step 2.
  - Phase 8: Step 3 (named "Optimization" in the commit messages).

  See `inkfuse/README.md` for the engine itself.
- `scripts/reproduce.sh`: builds the engine and runs the evaluation (calibration, then TPC-H at each scale factor).
- `scripts/make_general_profile.py`: fits the machine profile from the calibration run. `make_pruning_profile.py` provides helpers for it.

## Reproducing the results

**Requirements:**
- Linux on x86-64 with AVX-512. Steps 2 and 3 generate AVX-512 code.
- `clang-14`, `clang++-14`, CMake and `numactl`.
- Python 3 with numpy and pandas.
- Network access for the build, which fetches gflags, googletest and xxHash from GitHub.

```sh
git clone https://github.com/oCreaCo/2026_2_SIMD_ROF_InkFuse && cd 2026_2_SIMD_ROF_InkFuse

# TPC-H data: one directory of dbgen .tbl files per scale factor, e.g. /data/tpch/sf100
(cd inkfuse/reproduce && ./generate_tpch.sh 100 && mv data /data/tpch/sf100)

# Build, calibrate the machine profile, run 22 queries x 7 configurations per scale factor
scripts/reproduce.sh /data/tpch results               # SF1, SF10, SF100, SF300
SFS="1 10" scripts/reproduce.sh /data/tpch results    # a subset of the scale factors
```

**Output.** `scripts/reproduce.sh` writes:
- the profile to `results/calibration/machine_profile.txt`;
- one directory per scale factor, `results/sf<N>/`, holding:
  - `result_inkfuse_<backend>_<N>.csv`: latency per query and repetition;
  - `pipelines_inkfuse_<backend>_<N>.csv`: wall time, compile time, JIT fragments, estimates and the pruning decision per pipeline.

The header of the script lists:
- the configurations and their backend names;
- the repetitions;
- the environment variables for smaller runs;
- the time and memory of the README's run: about 14.5 h in all, and 431 GiB at SF300.

**Notes:**
- Run one InkFuse process at a time. Generated code goes to fixed paths `/tmp/<name>.{c,so}`.
- After `git checkout` or a reboot, run `make inkfuse_install_runtime` in `inkfuse/build` again. The JIT links against runtime objects in `/tmp` and includes a precompiled header built from the source tree. `scripts/reproduce.sh` does this itself.

**Unit tests:** run `make -j16 tester && ./tester` in `inkfuse/build`.

## References

1. B. Wagner, A. Kohn, P. Boncz, V. Leis. *Incremental Fusion: Unifying Compiled and Vectorized Query Execution.* ICDE 2024.
2. P. Menon, T. C. Mowry, A. Pavlo. *Relaxed Operator Fusion for In-Memory Databases: Making Compilation, Vectorization, and Prefetching Work Together At Last.* PVLDB 11(1), 2017.
3. T. Neumann. *Efficiently Compiling Efficient Query Plans for Modern Hardware.* PVLDB 4(9), 2011.
4. P. Boncz, M. Zukowski, N. Nes. *MonetDB/X100: Hyper-Pipelining Query Execution.* CIDR 2005.
5. A. Kohn, V. Leis, T. Neumann. *Adaptive Execution of Compiled Queries.* ICDE 2018.
6. K. A. Ross. *Conjunctive Selection Conditions in Main Memory.* PODS 2002.
7. S. Acharya, P. B. Gibbons, V. Poosala, S. Ramaswamy. *Join Synopses for Approximate Query Answering.* SIGMOD 1999.
8. P. Flajolet, É. Fusy, O. Gandouet, F. Meunier. *HyperLogLog: The Analysis of a Near-Optimal Cardinality Estimation Algorithm.* AofA 2007.
