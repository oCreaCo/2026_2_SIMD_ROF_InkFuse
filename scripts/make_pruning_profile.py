#!/usr/bin/env python3
"""Primitive costs and filter statistics of the fragment pruning cost model, from suboperator profiles.

Input: inkfuse_bench runs with the backends `interpreted` and `interpreted_prof` (same process, same queries).
Output:
  <out profile>            the base machine profile plus `nanos_per_call` and one `prim <id> <nanos per row>` per
                           suboperator id (MachineProfile::load).
  <run>/pruning_stats.txt  for every run: `sel <query> <pipeline> {<pass rate>}`, all filters of the pipeline in
                           order (SimdSplitStats::load). Group counts are not derived: a pipeline that reads an
                           aggregation stops early under a LIMIT (Q3 reads 10240 of its groups at SF10).

Costs (CPU time of one worker):
  t(suboperator) = profiled time - calls * (profiling overhead per call of its pipeline),
      overhead per call = (profiled pipeline wall - plain pipeline wall) * threads / calls of the pipeline
  nanos_per_call    = median of t / calls over the suboperators with < 1 row per call (>= 1000 calls)
  nanos_per_row[id] = max over the suboperators with that id and >= 32 rows per call (>= 100 calls) of
                      (t - calls * nanos_per_call) / rows, in all runs
  filter suboperators (ColumnFilterLogic*): nanos per input row = filter_base_nanos + filter_miss_nanos * b(q),
      q = pass rate of the filter, b = branch miss rate of an i.i.d. branch (Phase 7, SimdCutChoice::branchMissRate).
      (base, miss) is the upper envelope of all filter suboperators with the smallest total slack.
The maximum / envelope makes the estimate an upper bound for the calibration workload: a primitive costs more where
it reads its column from memory first and where a hash table is larger.

Usage: make_pruning_profile.py <base profile> <out profile> <threads> <run dir>:<sf> [<run dir>:<sf> ...]"""
import sys
import numpy as np
import pandas as pd

MIN_ROWS_PER_CALL = 32
# SimdCutChoice::branchMissRate (results/phase7/microbench/branch_q.tsv).
BRANCH_CURVE = [(0.0, 0.0), (0.01, 0.0180), (0.05, 0.0642), (0.15, 0.1780), (0.30, 0.3594), (0.50, 0.5003), (0.70, 0.3517), (0.85, 0.1673), (0.95, 0.0573), (0.99, 0.0123), (1.0, 0.0)]


def branch_miss_rate(q):
    return float(np.interp(q, [x for x, _ in BRANCH_CURVE], [y for _, y in BRANCH_CURVE]))


def is_filter(ids):
    return ids.str.contains('FilterLogic')


def filter_points(s, g, c_call):
    """(b(q), nanos per input row) of every filter suboperator position with enough rows per call."""
    overhead = g.groupby(['query', 'pipeline']).overhead.first()
    m = s.groupby(['query', 'pipeline', 'subop']).agg(id=('id', 'first'), calls=('calls', 'median'), rows_in=('rows_in', 'median'), rows_out=('rows_out', 'median'), nanos=('nanos', 'median')).reset_index()
    m = m[is_filter(m.id)].join(overhead, on=['query', 'pipeline'])
    m['q'] = (m.rows_out / m.rows_in.clip(lower=1)).clip(upper=1)
    m['b'] = m.q.map(branch_miss_rate)
    m['c'] = ((m.nanos - m.calls * (m.overhead + c_call)) / m.rows_in.clip(lower=1)).clip(lower=0)
    return m


def upper_envelope(b, c):
    """(base, miss) >= 0 with base + miss * b_i >= c_i for all i and the smallest sum of slacks.
    The optimum of this two-variable LP is a line through two points, or the horizontal line through the top."""
    best = (float(c.max()), 0.0)
    slack = lambda base, miss: float((base + miss * b - c).sum())
    for i in range(len(b)):
        for j in range(len(b)):
            if b[j] - b[i] > 1e-9:
                miss = (c[j] - c[i]) / (b[j] - b[i]); base = c[i] - miss * b[i]
                if miss >= 0 and base >= 0 and (base + miss * b - c >= -1e-9).all() and slack(base, miss) < slack(*best):
                    best = (float(base), float(miss))
    return best


def load(run, sf, threads):
    s = pd.read_csv(f'{run}/subops_inkfuse_interpreted_prof_{sf}.csv')
    # A table scan provider has no input column: it handles the rows it provides.
    s['rows'] = np.where(s.rows_in > 0, s.rows_in, s.rows_out)
    wall = pd.read_csv(f'{run}/pipelines_inkfuse_interpreted_{sf}.csv').groupby(['query', 'pipeline']).wall_us.median() * 1e3
    wallp = pd.read_csv(f'{run}/pipelines_inkfuse_interpreted_prof_{sf}.csv').groupby(['query', 'pipeline']).wall_us.median() * 1e3
    # The suboperator order of an aggregation differs between runs: sum per id within a pipeline, median over reps.
    g = s.groupby(['query', 'pipeline', 'id', 'rep'])[['calls', 'rows', 'nanos']].sum().groupby(['query', 'pipeline', 'id']).median().reset_index()
    overhead = ((wallp - wall) * threads / g.groupby(['query', 'pipeline']).calls.sum()).clip(lower=0)
    g = g.join(overhead.rename('overhead'), on=['query', 'pipeline'])
    g['t'] = (g.nanos - g.calls * g.overhead).clip(lower=0)
    return s, g


def stats_lines(s):
    """`sel` lines from the per-position profile `s` of one run."""
    m = s.groupby(['query', 'pipeline', 'subop']).agg(id=('id', 'first'), rows_in=('rows_in', 'median'), rows_out=('rows_out', 'median')).reset_index()
    lines = []
    for (q, p), d in m.groupby(['query', 'pipeline'], sort=False):
        d = d.sort_values('subop')
        # The suboperators of one filter follow each other; the next filter's scope leaves a gap in the positions.
        logic = d[d.id.str.startswith(('ColumnFilterLogic', 'ColumnSelfFilterLogic'))]
        rates, last = [], None
        for _, r in logic.iterrows():
            if last is None or r.subop != last + 1:
                rates.append(r.rows_out / r.rows_in if r.rows_in > 0 else 1.0)
            last = r.subop
        if rates:
            lines.append(f"sel {q} {p} " + ' '.join(f'{x:.6f}' for x in rates))
    return lines


def fit(ss, gs):
    """(nanos_per_call, nanos_per_row by id without the filters, (filter base, filter miss), filter points)."""
    g = pd.concat(gs)
    few = g[(g.rows / g.calls < 1) & (g.calls >= 1000)]
    c_call = float((few.t / few.calls).median())
    many = g[(g.rows / g.calls >= MIN_ROWS_PER_CALL) & (g.calls >= 100) & ~is_filter(g.id)].copy()
    many['c_row'] = ((many.t - many.calls * c_call) / many.rows).clip(lower=0)
    points = pd.concat([filter_points(s, gk, c_call) for s, gk in zip(ss, gs)])
    points = points[(points.rows_in / points.calls >= MIN_ROWS_PER_CALL) & (points.calls >= 100)]
    return c_call, many.groupby('id').c_row.max(), upper_envelope(points.b.values, points.c.values), points


def main():
    base, out, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
    runs = [a.rsplit(':', 1) for a in sys.argv[4:]]
    ss, gs = [], []
    for run, sf in runs:
        s, g = load(run, sf, threads)
        ss.append(s)
        gs.append(g.assign(run=run))
        with open(f'{run}/pruning_stats.txt', 'w') as f:
            f.write(f'# Fragment pruning statistics from the suboperator profile of {run} (scripts/make_pruning_profile.py)\n')
            f.write('\n'.join(stats_lines(s)) + '\n')
    c_call, c_row, (base_nanos, miss_nanos), points = fit(ss, gs)
    with open(out, 'w') as f:
        f.write(open(base).read().rstrip('\n') + '\n')
        f.write(f"# Primitive costs from {', '.join(r for r, _ in runs)} (scripts/make_pruning_profile.py)\n")
        f.write(f'nanos_per_call {c_call:.2f}\n')
        f.write(f'filter_base_nanos {base_nanos:.4f}\n')
        f.write(f'filter_miss_nanos {miss_nanos:.4f}\n')
        for i, v in c_row.sort_index().items():
            f.write(f'prim {i} {v:.4f}\n')
    g = pd.concat(gs)
    print(f'nanos_per_call {c_call:.1f} ns, {len(c_row)} primitive costs, largest {c_row.max():.1f} ns ({c_row.idxmax()})')
    print(f'filter: {base_nanos:.2f} + {miss_nanos:.2f} * b(q) ns per input row, envelope of {len(points)} filter suboperators')
    print(f'suboperator ids without a cost (never >= {MIN_ROWS_PER_CALL} rows per call): {sorted(set(g.id[~is_filter(g.id)]) - set(c_row.index))}')


if __name__ == '__main__':
    main()
