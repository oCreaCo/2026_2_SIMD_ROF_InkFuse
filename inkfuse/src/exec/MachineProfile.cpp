#include "exec/MachineProfile.h"
#include "algebra/Print.h"
#include "algebra/TableScan.h"
#include "codegen/IR.h"
#include "codegen/backend_c/BackendC.h"
#include "exec/FuseChunk.h"
#include "exec/InterruptableJob.h"
#include "exec/QueryExecutor.h"
#include "storage/Relation.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <memory>
#include <pthread.h>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace inkfuse {

namespace {

/// Same placement as the workers of a pipeline: worker k runs on CPU k.
void pinToCpu(size_t cpu) {
   cpu_set_t cpuset;
   CPU_ZERO(&cpuset);
   CPU_SET(cpu, &cpuset);
   pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

/// Read-only bandwidth of a table scan: all workers take morsels of DEFAULT_CHUNK_SIZE rows of `streams` shared
/// columns (8 bytes per row each) from an atomic counter and sum them, like the scan of a pipeline.
/// The pattern matters. On the project's server (20 workers, memory node 0; results/phase9/pruning_cost_model/
/// bw_microbench) this scan reads 62 / 82 / 86 GB/s with 1 / 4 / 8 columns, private arrays per worker only 59 GB/s.
/// The result is the best round of the best column count: the bandwidth no scan exceeds.
double measureBandwidth(size_t threads) {
   constexpr size_t max_streams = 8;
   constexpr size_t rows = (256ull << 20) / sizeof(uint64_t);
   constexpr std::array<size_t, 3> stream_counts{1, 4, 8};
   constexpr size_t rounds = 5;
   const size_t steps = stream_counts.size() * rounds;
   std::vector<std::unique_ptr<uint64_t[]>> columns;
   for (size_t s = 0; s < max_streams; ++s) {
      // Not value-initialized: the workers touch the pages first.
      columns.emplace_back(new uint64_t[rows]);
   }
   std::vector<double> bandwidth(steps, 0.0);
   std::vector<uint64_t> sums(threads, 0);
   // The workers take the time themselves: the coordinating thread may wake up late next to 20 busy workers.
   using TimePoint = std::chrono::steady_clock::time_point;
   std::vector<TimePoint> started(threads);
   std::vector<TimePoint> stopped(threads);
   std::atomic<size_t> next_row{0};
   pthread_barrier_t barrier;
   pthread_barrier_init(&barrier, nullptr, threads + 1);
   std::vector<std::thread> workers;
   for (size_t t = 0; t < threads; ++t) {
      workers.emplace_back([&, t]() {
         pinToCpu(t);
         const size_t slice = rows / threads;
         for (auto& column : columns) {
            std::fill(column.get() + slice * t, column.get() + (t + 1 == threads ? rows : slice * (t + 1)), t + 1);
         }
         for (size_t step = 0; step < steps; ++step) {
            const size_t streams = stream_counts[step / rounds];
            pthread_barrier_wait(&barrier);
            started[t] = std::chrono::steady_clock::now();
            uint64_t sum = 0;
            for (;;) {
               const size_t begin = next_row.fetch_add(DEFAULT_CHUNK_SIZE);
               if (begin >= rows) {
                  break;
               }
               const size_t end = std::min(begin + DEFAULT_CHUNK_SIZE, rows);
               for (size_t s = 0; s < streams; ++s) {
                  const uint64_t* column = columns[s].get();
                  for (size_t row = begin; row < end; ++row) {
                     sum += column[row];
                  }
               }
            }
            sums[t] += sum;
            stopped[t] = std::chrono::steady_clock::now();
            pthread_barrier_wait(&barrier);
         }
      });
   }
   for (size_t step = 0; step < steps; ++step) {
      // All workers wait at the barrier once the pages are touched (step 0) or the last step is done.
      next_row.store(0);
      pthread_barrier_wait(&barrier);
      pthread_barrier_wait(&barrier);
      // All workers are done and wait for the next step: from the first start to the last stop.
      const double seconds = std::chrono::duration<double>(*std::max_element(stopped.begin(), stopped.end()) - *std::min_element(started.begin(), started.end())).count();
      bandwidth[step] = static_cast<double>(stream_counts[step / rounds] * rows * sizeof(uint64_t)) / seconds;
   }
   for (auto& worker : workers) {
      worker.join();
   }
   pthread_barrier_destroy(&barrier);
   if (std::any_of(sums.begin(), sums.end(), [](uint64_t sum) { return sum == 0; })) {
      throw std::runtime_error("bandwidth calibration did not read its data");
   }
   return *std::max_element(bandwidth.begin(), bandwidth.end());
}

/// Fixed cost of one compilation: an empty function with the global runtime definitions every fragment includes,
/// through the same backend (clang process, link, dlopen). Every JIT fragment takes longer.
/// Not a minimal pipeline: clang vectorizes its bare copy loop, which takes 14 ms longer than the fragments of
/// the TPC-H queries (104.6 vs 90.6 ms, results/phase9/pruning_cost_model/notes.md).
double compileEmptyProgram(const std::string& name) {
   const auto start = std::chrono::steady_clock::now();
   IR::Program program(name, false);
   {
      auto ir_builder = program.getIRBuilder();
      auto fct = std::make_shared<IR::Function>(IR::Function("execute", {}, {}, IR::UnsignedInt::build(1)));
      auto fct_builder = ir_builder.createFunctionBuilder(std::move(fct));
      fct_builder.appendStmt(IR::ReturnStmt::build(IR::ConstExpr::build(IR::UI<1>::build(0))));
      fct_builder.finalize();
   }
   BackendC backend;
   auto c_program = backend.generate(program);
   InterruptableJob interrupt;
   c_program->compileToMachinecode(interrupt);
   c_program->link();
   if (!c_program->getFunction("execute")) {
      throw std::runtime_error("compile calibration did not produce code");
   }
   return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

/// Kernels of the fused filter loop constants, compiled like the generated code (BackendProgramC: clang-14
/// -march=native -O3) with its loop pragma: the loops stay scalar, a filter stays a branch.
constexpr const char* filter_kernels = R"kernels(#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* The core clock: 16 dependent additions (one cycle each) per iteration. */
uint64_t clock_chain(uint64_t n) {
   uint64_t x = 0;
   for (uint64_t i = 0; i < n; ++i) {
      __asm__ volatile("add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\t"
                       "add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0"
                       : "+r"(x));
   }
   return x;
}

/* A fused filter loop: the branch on k[i] < t, a passing row writes its key. */
size_t filter(const int32_t* k, size_t n, int32_t t, int32_t* out) {
   size_t c = 0;
#pragma clang loop vectorize(disable)
   for (size_t i = 0; i < n; ++i) {
      if (k[i] < t) {
         out[c++] = k[i];
      }
   }
   return c;
}

/* A passing row writes one 8-byte value. */
size_t store_one(const int32_t* k, const double* v, size_t n, int32_t t, double* out) {
   size_t c = 0;
#pragma clang loop vectorize(disable)
   for (size_t i = 0; i < n; ++i) {
      if (k[i] < t) {
         out[c++] = v[i];
      }
   }
   return c;
}

/* A passing row packs 4 + 8 + 8 bytes into a key buffer at runtime offsets and copies the 20-byte key. */
size_t pack_key(const int32_t* k, const int32_t* w, const double* v, size_t n, int32_t t, char* out, size_t a, size_t b, size_t d) {
   char scratch[32];
   size_t c = 0;
#pragma clang loop vectorize(disable)
   for (size_t i = 0; i < n; ++i) {
      if (k[i] < t) {
         *(int32_t*) (scratch + a) = w[i];
         *(double*) (scratch + b) = v[i];
         *(double*) (scratch + d) = v[i] + 1;
         memcpy(out + 20 * (c++ & 511), scratch, 20);
      }
   }
   return c;
}

/* The boundary of two fragments: the producer writes W 8-byte columns of 512 rows, the consumer reads them back. */
#define BOUNDARY(W)                                                                    \
   uint64_t boundary_##W(const int32_t* w, size_t n, uint64_t* buf) {                  \
      uint64_t acc[W] = {0};                                                           \
      for (size_t base = 0; base < n; base += 512) {                                   \
         const size_t end = base + 512 < n ? base + 512 : n;                           \
         _Pragma("clang loop vectorize(disable)") for (size_t i = base; i < end; ++i)  \
            _Pragma("unroll") for (int j = 0; j < W; ++j) buf[j * 512 + (i - base)] = (uint64_t) w[i] + j; \
         _Pragma("clang loop vectorize(disable)") for (size_t i = base; i < end; ++i)  \
            _Pragma("unroll") for (int j = 0; j < W; ++j) acc[j] += buf[j * 512 + (i - base)]; \
      }                                                                                \
      uint64_t sum = 0;                                                                \
      for (int j = 0; j < W; ++j) sum += acc[j];                                       \
      return sum;                                                                      \
   }
BOUNDARY(1)
BOUNDARY(2)
BOUNDARY(3)
BOUNDARY(4)
BOUNDARY(6)
)kernels";

/// Nanoseconds per row of `kernel` over `rows` rows: the fastest of 7 runs.
template <typename Kernel>
double nanosPerRow(size_t rows, Kernel&& kernel) {
   double best = 1e30;
   for (size_t run = 0; run < 7; ++run) {
      const auto start = std::chrono::steady_clock::now();
      kernel();
      best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count());
   }
   return best / static_cast<double>(rows);
}

/// Least squares slope through the origin.
double slopeThroughOrigin(const std::vector<std::pair<double, double>>& points) {
   double xy = 0;
   double xx = 0;
   for (const auto& [x, y] : points) {
      xy += x * y;
      xx += x * x;
   }
   return xx > 0 ? xy / xx : 0;
}

/// The constants of the fused filter loop (MachineProfile::branch_miss_cycles ... core_cycles_per_ns), on CPU 0.
/// Ported from the standalone microbenchmarks of the term project (results/phase7/microbench,
/// results/phase9/general_cost_model/microbench).
/// - Branch: the keys of `filter` pass with rate q and change their outcome with rate t between consecutive rows
///   (a two-state Markov chain; i.i.d. rows: t = 2 q (1 - q)). No branch mispredicts at q = 0 and q = 1, so the time
///   without mispredicts at q is linear between those two. The rest is mispredicts. An i.i.d. branch with q = 0.5
///   cannot be predicted: it mispredicts on half the rows, which gives the cost of one mispredict.
/// - Store-to-load forwarding: `pack_key` minus `store_one` on sorted keys (no mispredicts), per passing row.
/// - Boundary: the slope of `boundary_<W>` over the row width 8 to 48 bytes.
void measureFilterLoop(MachineProfile& profile, const std::string& name) {
   BackendC backend;
   BackendProgramC program(backend, filter_kernels, name);
   InterruptableJob interrupt;
   program.compileToMachinecode(interrupt, false);
   program.link();
   auto clock_chain = reinterpret_cast<uint64_t (*)(uint64_t)>(program.getFunction("clock_chain"));
   auto filter = reinterpret_cast<size_t (*)(const int32_t*, size_t, int32_t, int32_t*)>(program.getFunction("filter"));
   auto store_one = reinterpret_cast<size_t (*)(const int32_t*, const double*, size_t, int32_t, double*)>(program.getFunction("store_one"));
   auto pack_key = reinterpret_cast<size_t (*)(const int32_t*, const int32_t*, const double*, size_t, int32_t, char*, size_t, size_t, size_t)>(
      program.getFunction("pack_key"));
   const std::array<std::pair<size_t, uint64_t (*)(const int32_t*, size_t, uint64_t*)>, 5> boundary{{
      {8, reinterpret_cast<uint64_t (*)(const int32_t*, size_t, uint64_t*)>(program.getFunction("boundary_1"))},
      {16, reinterpret_cast<uint64_t (*)(const int32_t*, size_t, uint64_t*)>(program.getFunction("boundary_2"))},
      {24, reinterpret_cast<uint64_t (*)(const int32_t*, size_t, uint64_t*)>(program.getFunction("boundary_3"))},
      {32, reinterpret_cast<uint64_t (*)(const int32_t*, size_t, uint64_t*)>(program.getFunction("boundary_4"))},
      {48, reinterpret_cast<uint64_t (*)(const int32_t*, size_t, uint64_t*)>(program.getFunction("boundary_6"))},
   }};
   if (!clock_chain || !filter || !store_one || !pack_key || std::any_of(boundary.begin(), boundary.end(), [](const auto& b) { return !b.second; })) {
      throw std::runtime_error("filter loop calibration did not produce code");
   }
   // On CPU 0, like worker 0. An exception of the thread is rethrown here.
   std::exception_ptr error;
   std::thread worker([&]() {
      try {
         pinToCpu(0);
         constexpr size_t rows = 20'000'000;
         constexpr int32_t threshold = 500;
         constexpr int32_t domain = 1000;
         std::vector<int32_t> keys(rows);
         std::vector<int32_t> values32(rows);
         std::vector<double> values(rows);
         std::vector<int32_t> out(rows);
         std::vector<double> out_values(rows);
         std::vector<char> out_keys(20 * 512);
         std::vector<uint64_t> buf(8 * 512);
         for (size_t row = 0; row < rows; ++row) {
            values32[row] = static_cast<int32_t>(row);
            values[row] = static_cast<double>(row);
         }
         uint64_t sink = 0;
         // Core clock.
         constexpr uint64_t chain_iterations = 20'000'000;
         const double chain_nanos = nanosPerRow(chain_iterations, [&]() { sink += clock_chain(chain_iterations); });
         const double cycles_per_ns = 16.0 / chain_nanos;
         // Keys whose outcome passes with rate q and changes with rate t (xorshift, a fixed seed).
         uint64_t state = 42;
         auto next = [&]() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            return state;
         };
         auto uniform = [&]() { return static_cast<double>(next() >> 11) / 9007199254740992.0; };
         // Returns the measured pass and transition rates.
         auto fill = [&](double q, double t) {
            // P(fail -> pass) = up, P(pass -> fail) = down: stationary pass rate up / (up + down) = q, transitions 2 q down = t.
            const double up = q < 1 ? t / (2 * (1 - q)) : 1;
            const double down = q > 0 ? t / (2 * q) : 1;
            bool pass = uniform() < q;
            size_t passed = 0;
            size_t changes = 0;
            for (size_t row = 0; row < rows; ++row) {
               const bool before = pass;
               if (q <= 0) {
                  pass = false;
               } else if (q >= 1) {
                  pass = true;
               } else if (uniform() < (pass ? down : up)) {
                  pass = !pass;
               }
               changes += row > 0 && pass != before;
               passed += pass;
               keys[row] = pass ? static_cast<int32_t>(next() % threshold) : threshold + static_cast<int32_t>(next() % (domain - threshold));
            }
            return std::pair<double, double>{static_cast<double>(passed) / rows, static_cast<double>(changes) / (rows - 1)};
         };
         auto filterNanos = [&]() { return nanosPerRow(rows, [&]() { sink += filter(keys.data(), rows, threshold, out.data()); }); };
         fill(0, 0);
         const double none = filterNanos();
         fill(1, 0);
         const double all = filterNanos();
         auto mispredictNanos = [&](double pass_rate, double nanos) { return std::max(0.0, nanos - (none + pass_rate * (all - none))); };
         // i.i.d. rows.
         constexpr std::array<double, 9> rates{0.01, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 0.99};
         std::vector<std::pair<double, double>> iid;
         double half = 0;
         for (const double q : rates) {
            const double pass_rate = fill(q, 2 * q * (1 - q)).first;
            iid.emplace_back(pass_rate, mispredictNanos(pass_rate, filterNanos()));
            if (q == 0.50) {
               half = iid.back().second / 0.5;
            }
         }
         if (half <= 0) {
            throw std::runtime_error("filter loop calibration: no mispredicts at pass rate 0.5");
         }
         profile.branch_miss_curve = {{0.0, 0.0}};
         for (const auto& [pass_rate, nanos] : iid) {
            profile.branch_miss_curve.emplace_back(pass_rate, nanos / half);
         }
         profile.branch_miss_curve.emplace_back(1.0, 0.0);
         // Clustered rows: the misses on the rows where few outcomes change, the slope over the transitions.
         std::vector<std::tuple<double, double, double>> clustered;
         for (const double q : {0.15, 0.30, 0.50, 0.70, 0.85}) {
            for (const double share : {0.02, 0.05, 0.1, 0.2, 0.3}) {
               const auto [pass_rate, changes] = fill(q, share * 2 * q * (1 - q));
               clustered.emplace_back(pass_rate, changes, mispredictNanos(pass_rate, filterNanos()) / half);
            }
         }
         // The rows on the transition branch of min(b(q), c * t): fixed point from c = 1.
         double per_transition = 1;
         for (size_t round = 0; round < 20; ++round) {
            std::vector<std::pair<double, double>> points;
            for (const auto& [pass_rate, changes, misses] : clustered) {
               // branchMissRate(q, 1): b(q) of the new curve (b <= 0.5 < per_transition).
               if (per_transition * changes < profile.branchMissRate(pass_rate, 1)) {
                  points.emplace_back(changes, misses);
               }
            }
            per_transition = slopeThroughOrigin(points);
         }
         // Store-to-load forwarding: sorted keys, half of them pass.
         for (size_t row = 0; row < rows; ++row) {
            keys[row] = static_cast<int32_t>(row * domain / rows);
         }
         const double one = nanosPerRow(rows, [&]() { sink += store_one(keys.data(), values.data(), rows, threshold, out_values.data()); });
         volatile size_t offset_a = 0;
         volatile size_t offset_b = 4;
         volatile size_t offset_d = 12;
         const double packed = nanosPerRow(rows, [&]() { sink += pack_key(keys.data(), values32.data(), values.data(), rows, threshold, out_keys.data(), offset_a, offset_b, offset_d); });
         // Boundary.
         std::vector<std::pair<double, double>> widths;
         for (const auto& width : boundary) {
            widths.emplace_back(width.first, nanosPerRow(rows, [&]() { sink += width.second(values32.data(), rows, buf.data()); }));
         }
         double mean_bytes = 0;
         double mean_nanos = 0;
         for (const auto& [bytes, nanos] : widths) {
            mean_bytes += bytes / widths.size();
            mean_nanos += nanos / widths.size();
         }
         std::vector<std::pair<double, double>> centered;
         for (const auto& [bytes, nanos] : widths) {
            centered.emplace_back(bytes - mean_bytes, nanos - mean_nanos);
         }
         if (sink == 0) {
            throw std::runtime_error("filter loop calibration did not run");
         }
         profile.core_cycles_per_ns = cycles_per_ns;
         profile.branch_miss_cycles = half * cycles_per_ns;
         profile.misses_per_transition = per_transition;
         profile.stlf_cycles_per_passing_row = (packed - one) / 0.5 * cycles_per_ns;
         profile.boundary_cycles_per_byte = slopeThroughOrigin(centered) * cycles_per_ns;
      } catch (...) {
         error = std::current_exception();
      }
   });
   worker.join();
   if (error) {
      std::rethrow_exception(error);
   }
}

/// The smallest query: scan one row of one column and print it. One pipeline, one JIT fragment.
PipelineExecutor::PipelineStats runTinyQuery(PipelineExecutor::ExecutionMode mode, const std::string& name, size_t threads) {
   StoredRelation rel;
   auto& col = rel.attachPODColumn("c", IR::SignedInt::build(4));
   col.loadValue("1", 1);
   auto scan = TableScan::build(rel, std::vector<std::string>{"c"}, "scan");
   std::vector<const IU*> out_ius{scan->getOutput()[0]};
   std::vector<RelAlgOpPtr> children;
   children.push_back(std::move(scan));
   auto print = Print::build(std::move(children), std::move(out_ius), {"c"});
   std::stringstream sink;
   print->printer->setOstream(sink);
   auto control_block = std::make_shared<PipelineExecutor::QueryControlBlock>(std::move(print));
   return QueryExecutor::runQuery(control_block, mode, name, threads);
}

}

MachineProfile MachineProfile::calibrate(size_t threads_) {
   MachineProfile profile;
   profile.threads = threads_;
   // The generated code lives at /tmp/<name>.so: unique names per process and run.
   const std::string prefix = "calib_" + std::to_string(getpid()) + "_";
   // Fixed pipeline time: the 90th percentile of an interpreted pipeline over one row.
   std::vector<size_t> walls;
   for (size_t run = 0; run < 30; ++run) {
      const auto stats = runTinyQuery(PipelineExecutor::ExecutionMode::Interpreted, prefix + "i" + std::to_string(run), threads_);
      walls.push_back(stats.pipelines.at(0).wall_microseconds);
   }
   std::sort(walls.begin(), walls.end());
   profile.pipeline_overhead_seconds = 1e-6 * static_cast<double>(walls[walls.size() * 9 / 10]);
   // Compilation: the fastest of several empty programs. Nothing else runs.
   double fastest = compileEmptyProgram(prefix + "c0");
   for (size_t run = 1; run < 7; ++run) {
      fastest = std::min(fastest, compileEmptyProgram(prefix + "c" + std::to_string(run)));
   }
   profile.min_compile_seconds = fastest;
   // The fused filter loop on one core. Nothing else runs.
   measureFilterLoop(profile, prefix + "filter");
   // Last: the 2 GiB of the bandwidth measurement must not disturb the other two.
   profile.bytes_per_second = measureBandwidth(threads_);
   return profile;
}

MachineProfile MachineProfile::load(const std::string& path) {
   std::ifstream in(path);
   if (!in) {
      throw std::runtime_error("cannot open machine profile " + path);
   }
   MachineProfile profile;
   bool measured_curve = false;
   for (std::string line; std::getline(in, line);) {
      if (line.empty() || line[0] == '#') {
         continue;
      }
      std::istringstream fields(line);
      std::string key;
      double value;
      if (line.rfind("prim ", 0) == 0) {
         std::string id;
         if (!(fields >> key >> id >> value)) {
            throw std::runtime_error("bad machine profile line: " + line);
         }
         profile.nanos_per_row[id] = value;
         if (fields >> value) {
            profile.compiled_nanos_per_row[id] = value;
         }
         continue;
      }
      if (line.rfind("chain ", 0) == 0) {
         std::string id;
         if (!(fields >> key >> id >> value)) {
            throw std::runtime_error("bad machine profile line: " + line);
         }
         profile.chain_nanos[id] = value;
         if (fields >> value) {
            profile.compiled_chain_nanos[id] = value;
         }
         continue;
      }
      if (line.rfind("ht ", 0) == 0) {
         std::string id;
         TablePoint point;
         if (!(fields >> key >> id >> point.bytes >> point.nanos >> point.compiled_nanos)) {
            throw std::runtime_error("bad machine profile line: " + line);
         }
         if (!(fields >> point.miss_nanos >> point.compiled_miss_nanos)) {
            point.miss_nanos = point.nanos;
            point.compiled_miss_nanos = point.compiled_nanos;
         }
         auto& points = profile.table_nanos[id];
         points.insert(std::upper_bound(points.begin(), points.end(), point, [](const TablePoint& a, const TablePoint& b) { return a.bytes < b.bytes; }), point);
         continue;
      }
      if (line.rfind("branch_miss ", 0) == 0) {
         // The first point replaces the default curve.
         std::pair<double, double> point;
         if (!(fields >> key >> point.first >> point.second)) {
            throw std::runtime_error("bad machine profile line: " + line);
         }
         if (!measured_curve) {
            profile.branch_miss_curve.clear();
            measured_curve = true;
         }
         auto& points = profile.branch_miss_curve;
         points.insert(std::upper_bound(points.begin(), points.end(), point), point);
         continue;
      }
      if (line.rfind("task ", 0) == 0) {
         std::string kind;
         std::pair<double, double> point;
         if (!(fields >> key >> kind >> point.first >> point.second)) {
            throw std::runtime_error("bad machine profile line: " + line);
         }
         auto& points = profile.task_seconds[kind];
         points.insert(std::upper_bound(points.begin(), points.end(), point), point);
         continue;
      }
      if (!(fields >> key >> value)) {
         throw std::runtime_error("bad machine profile line: " + line);
      }
      if (key == "compiled_filter_ratio") {
         profile.compiled_filter_ratio = value;
      } else if (key == "compiled_row_nanos") {
         profile.compiled_row_nanos = value;
      } else if (key == "compiled_memory_ratio") {
         profile.compiled_memory_ratio = value;
      } else if (key == "simd_agg_row_nanos") {
         profile.simd_agg_row_nanos = value;
      } else if (key == "simd_agg_cell_nanos") {
         profile.simd_agg_cell_nanos = value;
      } else if (key == "compile_base_seconds") {
         profile.compile_base_seconds = value;
      } else if (key == "compile_seconds_per_subop") {
         profile.compile_seconds_per_subop = value;
      } else if (key == "compile_seconds_per_fragment") {
         profile.compile_seconds_per_fragment = value;
      } else if (key == "compile_seconds_per_simd_subop") {
         profile.compile_seconds_per_simd_subop = value;
      } else if (key == "compile_simd_agg_seconds") {
         profile.compile_simd_agg_seconds = value;
      } else if (key == "compile_seconds_per_simd_agg_cell") {
         profile.compile_seconds_per_simd_agg_cell = value;
      } else if (key == "nanos_per_call") {
         profile.nanos_per_call = value;
      } else if (key == "memory_nanos_per_byte") {
         profile.memory_nanos_per_byte = value;
      } else if (key == "filter_base_nanos") {
         profile.filter_base_nanos = value;
      } else if (key == "filter_miss_nanos") {
         profile.filter_miss_nanos = value;
      } else if (key == "threads") {
         profile.threads = static_cast<size_t>(value);
      } else if (key == "bytes_per_second") {
         profile.bytes_per_second = value;
      } else if (key == "pipeline_overhead_seconds") {
         profile.pipeline_overhead_seconds = value;
      } else if (key == "min_compile_seconds") {
         profile.min_compile_seconds = value;
      } else if (key == "branch_miss_cycles") {
         profile.branch_miss_cycles = value;
      } else if (key == "misses_per_transition") {
         profile.misses_per_transition = value;
      } else if (key == "stlf_cycles_per_passing_row") {
         profile.stlf_cycles_per_passing_row = value;
      } else if (key == "boundary_cycles_per_byte") {
         profile.boundary_cycles_per_byte = value;
      } else if (key == "core_cycles_per_ns") {
         profile.core_cycles_per_ns = value;
      } else if (key == "nanos_per_row_and_subop") {
         // Constant of the first pruning cost model, written by earlier versions. Not used any more.
      } else {
         throw std::runtime_error("unknown machine profile key: " + key);
      }
   }
   return profile;
}

void MachineProfile::save(const std::string& path) const {
   std::ofstream out(path);
   if (!out) {
      throw std::runtime_error("cannot write machine profile " + path);
   }
   out << "# InkFuse machine profile (fragment pruning cost model)\n"
       << "threads " << threads << "\n"
       << "bytes_per_second " << bytes_per_second << "\n"
       << "pipeline_overhead_seconds " << pipeline_overhead_seconds << "\n"
       << "min_compile_seconds " << min_compile_seconds << "\n"
       << "branch_miss_cycles " << branch_miss_cycles << "\n"
       << "misses_per_transition " << misses_per_transition << "\n"
       << "stlf_cycles_per_passing_row " << stlf_cycles_per_passing_row << "\n"
       << "boundary_cycles_per_byte " << boundary_cycles_per_byte << "\n"
       << "core_cycles_per_ns " << core_cycles_per_ns << "\n";
   for (const auto& [q, misses] : branch_miss_curve) {
      out << "branch_miss " << q << " " << misses << "\n";
   }
   if (!nanos_per_row.empty()) {
      out << "nanos_per_call " << nanos_per_call << "\n";
      out << "memory_nanos_per_byte " << memory_nanos_per_byte << "\n";
      out << "filter_base_nanos " << filter_base_nanos << "\n";
      out << "filter_miss_nanos " << filter_miss_nanos << "\n";
      // A primitive without a compiled cost: the interpreted one.
      auto compiled = [](const std::map<std::string, double>& costs, const std::string& id, double nanos) {
         const auto it = costs.find(id);
         return it == costs.end() ? nanos : it->second;
      };
      for (const auto& [id, nanos] : nanos_per_row) {
         out << "prim " << id << " " << nanos << " " << compiled(compiled_nanos_per_row, id, nanos) << "\n";
      }
      for (const auto& [id, points] : table_nanos) {
         for (const TablePoint& point : points) {
            out << "ht " << id << " " << point.bytes << " " << point.nanos << " " << point.compiled_nanos << " " << point.miss_nanos << " "
                << point.compiled_miss_nanos << "\n";
         }
      }
      for (const auto& [id, nanos] : chain_nanos) {
         out << "chain " << id << " " << nanos << " " << compiled(compiled_chain_nanos, id, nanos) << "\n";
      }
      out << "compiled_filter_ratio " << compiled_filter_ratio << "\n";
      out << "compiled_row_nanos " << compiled_row_nanos << "\n";
      out << "compiled_memory_ratio " << compiled_memory_ratio << "\n";
      out << "simd_agg_row_nanos " << simd_agg_row_nanos << "\n";
      out << "simd_agg_cell_nanos " << simd_agg_cell_nanos << "\n";
      out << "compile_base_seconds " << compile_base_seconds << "\n";
      out << "compile_seconds_per_subop " << compile_seconds_per_subop << "\n";
      out << "compile_seconds_per_fragment " << compile_seconds_per_fragment << "\n";
      out << "compile_seconds_per_simd_subop " << compile_seconds_per_simd_subop << "\n";
      out << "compile_simd_agg_seconds " << compile_simd_agg_seconds << "\n";
      out << "compile_seconds_per_simd_agg_cell " << compile_seconds_per_simd_agg_cell << "\n";
      for (const auto& [kind, points] : task_seconds) {
         for (const auto& [bytes, seconds] : points) {
            out << "task " << kind << " " << bytes << " " << seconds << "\n";
         }
      }
   }
}

namespace {

/// The point of a table curve at `bytes` (0: unknown, the most expensive point).
MachineProfile::TablePoint atTableSize(const std::vector<MachineProfile::TablePoint>& points, double bytes) {
   if (bytes <= 0) {
      return *std::max_element(points.begin(), points.end(), [](const auto& a, const auto& b) { return a.nanos < b.nanos; });
   }
   if (bytes <= points.front().bytes) {
      return points.front();
   }
   if (bytes >= points.back().bytes) {
      return points.back();
   }
   const auto hi = std::upper_bound(points.begin(), points.end(), bytes, [](double b, const auto& point) { return b < point.bytes; });
   const auto lo = hi - 1;
   const double weight = std::log2(bytes / lo->bytes) / std::log2(hi->bytes / lo->bytes);
   auto between = [&](double MachineProfile::TablePoint::* value) { return (*lo).*value + weight * ((*hi).*value - (*lo).*value); };
   using Point = MachineProfile::TablePoint;
   return {bytes, between(&Point::nanos), between(&Point::compiled_nanos), between(&Point::miss_nanos), between(&Point::compiled_miss_nanos)};
}

}

namespace {

/// Characters of the longest common prefix of two suboperator ids that ends behind a `_`.
size_t commonTokens(const std::string& a, const std::string& b) {
   size_t common = 0;
   for (size_t k = 0; k < std::min(a.size(), b.size()) && a[k] == b[k]; ++k) {
      if (a[k] == '_') {
         common = k + 1;
      }
   }
   return common;
}

/// Interpreted and compiled cost per row of suboperator `id` (see MachineProfile::rowNanos).
MachineProfile::TablePoint primitiveCost(const MachineProfile& profile, const std::string& id, double table_bytes) {
   if (auto it = profile.table_nanos.find(id); it != profile.table_nanos.end()) {
      return atTableSize(it->second, table_bytes);
   }
   auto compiled = [&](const std::string& known, double nanos) {
      const auto it = profile.compiled_nanos_per_row.find(known);
      return it == profile.compiled_nanos_per_row.end() ? nanos : it->second;
   };
   if (auto it = profile.nanos_per_row.find(id); it != profile.nanos_per_row.end()) {
      return {0, it->second, compiled(id, it->second), it->second, compiled(id, it->second)};
   }
   // Not calibrated: the most expensive member of its family.
   size_t family = 0;
   MachineProfile::TablePoint cost;
   // The member, if it has no table curve: its compiled cost is looked up once, at the end.
   const std::string* member = nullptr;
   auto better = [&](const std::string& known, double nanos) {
      const size_t common = commonTokens(id, known);
      if (common > family || (common == family && nanos > cost.nanos)) {
         family = common;
         return true;
      }
      return false;
   };
   for (const auto& [known, nanos] : profile.nanos_per_row) {
      if (better(known, nanos)) {
         cost = {0, nanos, nanos, nanos, nanos};
         member = &known;
      }
   }
   for (const auto& [known, points] : profile.table_nanos) {
      const MachineProfile::TablePoint point = atTableSize(points, table_bytes);
      if (better(known, point.nanos)) {
         cost = point;
         member = nullptr;
      }
   }
   if (member) {
      cost.compiled_nanos = cost.compiled_miss_nanos = compiled(*member, cost.nanos);
   }
   return cost;
}

}

double MachineProfile::rowNanos(const std::string& id, double table_bytes, double match, double dominant) const {
   const TablePoint cost = primitiveCost(*this, id, table_bytes);
   const auto chain = chain_nanos.find(id);
   return std::max(cost.miss_nanos + match * (cost.nanos - cost.miss_nanos), chain == chain_nanos.end() ? 0.0 : dominant * chain->second);
}

double MachineProfile::compiledRowNanos(const std::string& id, double table_bytes, double match, double dominant) const {
   const TablePoint cost = primitiveCost(*this, id, table_bytes);
   // Its chain in compiled code; the interpreted one if the profile has no other.
   auto chain = compiled_chain_nanos.find(id);
   if (chain == compiled_chain_nanos.end() && (chain = chain_nanos.find(id)) == chain_nanos.end()) {
      return cost.compiled_miss_nanos + match * (cost.compiled_nanos - cost.compiled_miss_nanos);
   }
   return std::max(cost.compiled_miss_nanos + match * (cost.compiled_nanos - cost.compiled_miss_nanos), dominant * chain->second);
}

double MachineProfile::compileSeconds(const JitWork& work) const {
   if (compile_base_seconds <= 0) {
      return min_compile_seconds;
   }
   double seconds = compile_base_seconds + static_cast<double>(work.subops) * compile_seconds_per_subop;
   if (work.fragments > 1) {
      seconds += static_cast<double>(work.fragments - 1) * compile_seconds_per_fragment;
   }
   seconds += static_cast<double>(work.simd_subops) * compile_seconds_per_simd_subop;
   if (work.simd_agg_cells > 0) {
      seconds += compile_simd_agg_seconds + static_cast<double>(work.simd_agg_cells) * compile_seconds_per_simd_agg_cell;
   }
   return seconds;
}

double MachineProfile::taskSeconds(const std::string& kind, double table_bytes) const {
   const auto it = task_seconds.find(kind);
   if (it == task_seconds.end() || it->second.empty() || table_bytes <= 0) {
      return 0;
   }
   const auto& points = it->second;
   if (table_bytes <= points.front().first) {
      return points.front().second;
   }
   if (table_bytes >= points.back().first) {
      return points.back().second * table_bytes / points.back().first;
   }
   const auto hi = std::upper_bound(points.begin(), points.end(), table_bytes, [](double bytes, const auto& point) { return bytes < point.first; });
   const auto lo = hi - 1;
   const double weight = std::log(table_bytes / lo->first) / std::log(hi->first / lo->first);
   return lo->second * std::pow(hi->second / lo->second, weight);
}

double MachineProfile::branchMissRate(double q, double transitions) const {
   q = std::clamp(q, 0.0, 1.0);
   const auto& curve = branch_miss_curve;
   for (size_t k = 1; k < curve.size(); ++k) {
      if (q <= curve[k].first) {
         const auto [q0, m0] = curve[k - 1];
         const auto [q1, m1] = curve[k];
         const double iid = q1 > q0 ? m0 + (m1 - m0) * (q - q0) / (q1 - q0) : m1;
         return std::min(iid, misses_per_transition * std::max(transitions, 0.0));
      }
   }
   return 0.0;
}

MachineProfile& machineProfile() {
   static MachineProfile profile;
   return profile;
}

}
