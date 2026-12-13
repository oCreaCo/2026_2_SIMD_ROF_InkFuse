#!/usr/bin/env bash
# Reproduces the evaluation of README.md (Results): the machine profile, then TPC-H Q1-Q22 on 7 configurations at
# SF1, SF10, SF100 and SF300.
#
# Usage:  scripts/reproduce.sh <data root> [<output dir>=./results]
#   <data root>/sf<N>/ holds the dbgen .tbl files of scale factor N. inkfuse/reproduce/generate_tpch.sh <N> inkfuse
#   writes them (shuffled) to ./data; move that directory to <data root>/sf<N>.
#
# Configurations (inkfuse_bench backends):
#   InkFuse: fused, rof, interpreted, hybrid
#   Step 1:  hybrid_rof                            Hybrid with the ROF plan (probe cut rule) as compiled path
#   Step 2:  hybrid_rof_simd_auto_fs_agg           + SIMD split, Q19 filter split, SIMD aggregation
#   Step 3:  hybrid_rof_simd_auto_fs_agg_ccj_ex2   + compile core limit and fragment pruning (final configuration)
#
# Steps:
#   1. Build inkfuse_bench (Release, clang-14) in inkfuse/build and install the runtime objects and the SIMD
#      precompiled header to /tmp (make inkfuse_install_runtime).
#   2. Calibration: the calibration workload (inkfuse/src/exec/Calibration.h: generated tables and plans, no TPC-H
#      query) and the fit of the machine profile (scripts/make_general_profile.py). About 9 min.
#   3. Per scale factor one inkfuse_bench process: 22 queries x 7 configurations, interleaved (the order rotates every
#      repetition), 30 repetitions at SF1 and SF10, 10 at SF100 and SF300. At SF100 and SF300 a second process repeats
#      the queries whose median 10 repetitions do not pin down 30 times (short queries; Q18 takes one of two values per
#      repetition); the README takes these queries from that process (all 7 configurations).
#
# Conditions of the README: AMD EPYC 9754, 20 workers; the whole process tree (workers and clang) on CPUs 0-19 and the
# memory of NUMA node 0 (CPUs 0-19 must belong to that node). The README's run was in a cpuset cgroup
# (systemd-run --user -p AllowedCPUs=0-19 -p AllowedMemoryNodes=0); numactl below gives the process tree the same CPUs
# and memory. Time on that machine: about 14.5 h (SF300 about 9 h); peak memory at SF300 431 GiB.
# Never run two InkFuse processes at once: the generated code goes to fixed /tmp/<name>.{c,so} paths.
#
# Environment (optional): SFS ("1 10 100 300"), THREADS (20), NODE (0), PYTHON (python3 with numpy and pandas),
# REPS_SF<N> (repetitions), EXTRA_SF<N> (queries of the 30-repetition process, "" = none), CAL_ROWS (rows of the
# calibration fact table, 134217728), CAL_REPS (5).
#
# Output: <output dir>/calibration/machine_profile.txt, <output dir>/sf<N>/ and sf<N>_reps30/ with
#   result_inkfuse_<backend>_<N>.csv     end-to-end latency per query and repetition
#   pipelines_inkfuse_<backend>_<N>.csv  per pipeline: wall time, compile time, JIT fragments, estimates, pruning
#   bench.log, env.txt (binary, commit, arguments, CPU)
set -euo pipefail
if [[ $# -lt 1 ]]; then sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 1; fi
REPO=$(cd "$(dirname "$0")/.." && pwd)
SRC=$REPO/inkfuse
BUILD=$SRC/build
DATA_ROOT=$(readlink -f "$1")
OUT=$(readlink -m "${2:-results}")
PYTHON=${PYTHON:-python3}
THREADS=${THREADS:-20}
NODE=${NODE:-0}
SFS=${SFS:-1 10 100 300}
QUERIES=q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11,q12,q13,q14,q15,q16,q17,q18,q19,q20,q21,q22
BACKENDS=fused,rof,interpreted,hybrid,hybrid_rof,hybrid_rof_simd_auto_fs_agg,hybrid_rof_simd_auto_fs_agg_ccj_ex2
# The workers use CPUs 0..THREADS-1; the compile core limit pins clang to the last k of them.
PIN="numactl --physcpubind=0-$((THREADS - 1)) --membind=$NODE"

for sf in $SFS; do
  [[ -f $DATA_ROOT/sf$sf/lineitem.tbl ]] || { echo "missing $DATA_ROOT/sf$sf/lineitem.tbl"; exit 1; }
done
for tool in clang-14 clang++-14 cmake numactl; do
  command -v $tool > /dev/null || { echo "missing $tool"; exit 1; }
done
"$PYTHON" -c 'import numpy, pandas' || { echo "$PYTHON needs numpy and pandas"; exit 1; }
if pgrep "^inkfuse_" > /dev/null; then echo "another InkFuse process is running"; exit 1; fi

# 1. Build.
mkdir -p "$BUILD"
(cd "$BUILD" && cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-14 -DCMAKE_CXX_COMPILER=clang++-14 "$SRC" > /dev/null \
  && make -j16 inkfuse_bench && make inkfuse_install_runtime)
BENCH=$BUILD/inkfuse_bench
# The Hybrid backends keep one file descriptor per background compile job.
ulimit -n 100000

# One inkfuse_bench process in <dir> (it writes its CSV files to the working directory).
bench() {
  local dir=$1; shift
  mkdir -p "$dir"
  {
    echo "start: $(date -Iseconds)"
    echo "binary: $BENCH ($(sha256sum "$BENCH" | cut -d' ' -f1))"
    echo "commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "args: $*"
    echo "pin: $PIN"
    echo "jit: $(clang-14 --version | head -1)"
    echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//') x $(nproc) threads"
  } > "$dir/env.txt"
  local rc=0
  (cd "$dir" && $PIN "$BENCH" "$@" > bench.log 2>&1) || rc=$?
  echo "end: $(date -Iseconds), exit $rc" >> "$dir/env.txt"
  [[ $rc -eq 0 ]] || { echo "inkfuse_bench failed in $dir:"; tail -5 "$dir/bench.log"; exit $rc; }
}

# 2. Calibration and the machine profile.
CAL=$OUT/calibration
echo "$(date +%T) calibration -> $CAL"
bench "$CAL" -scale_factor calib -calibration_rows "${CAL_ROWS:-134217728}" -threads "$THREADS" -interleave \
  -repetitions "${CAL_REPS:-5}" -backends interpreted,interpreted_prof,rof_simd_auto_fs_agg \
  -calibrate_machine_profile machine_profile_base.txt
(cd "$CAL" && "$PYTHON" "$REPO/scripts/make_general_profile.py" machine_profile_base.txt machine_profile.txt "$THREADS" . calib > fit.txt)
PROFILE=$CAL/machine_profile.txt

# 3. TPC-H, 22 queries x 7 configurations per scale factor.
tpch() {
  local dir=$1 sf=$2 reps=$3 queries=$4
  echo "$(date +%T) SF$sf, $reps repetitions, $queries -> $dir"
  mkdir -p "$dir"
  ln -sfn "$DATA_ROOT/sf$sf" "$dir/data"   # inkfuse_bench reads ./data
  bench "$dir" -scale_factor "$sf" -threads "$THREADS" -interleave -repetitions "$reps" -queries "$queries" \
    -backends "$BACKENDS" -machine_profile "$PROFILE"
  rm -f "$dir/data"
}
for sf in $SFS; do
  reps=30; extra=
  [[ $sf == 100 ]] && { reps=10; extra=q2,q6,q11,q14,q18; }
  [[ $sf == 300 ]] && { reps=10; extra=q2,q6,q11,q14; }
  v=REPS_SF$sf; reps=${!v:-$reps}
  v=EXTRA_SF$sf; extra=${!v-$extra}
  tpch "$OUT/sf$sf" "$sf" "$reps" "$QUERIES"
  [[ -z $extra ]] || tpch "$OUT/sf${sf}_reps30" "$sf" 30 "$extra"
done
echo "$(date +%T) done: $OUT"
