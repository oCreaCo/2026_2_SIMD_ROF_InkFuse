#!/usr/bin/env python3
"""Machine profile of the general cost model from the calibration workload (inkfuse/src/exec/Calibration.h).

Input: one inkfuse_bench run with -calibration_rows <rows> and the backends
    interpreted, interpreted_prof, rof_simd_auto_fs_agg
(same process). Nothing in it depends on the queries the profile is used for.
Output: the base profile (machine constants of MachineProfile::calibrate) plus

  nanos_per_call            one call of an interpreted suboperator on a morsel
  memory_nanos_per_byte     wait of the suboperator that reads a table column first, per byte
  prim <id> <ns> <compiled ns>
                            cost per input row of a primitive, the row in the cache
  chain <id> <ns> <compiled ns>
                            cost per row of an aggregate state that row after row updates (dependency chain)
  ht <id> <bytes> <ns> <compiled ns> <miss ns> <compiled miss ns>
                            cost per row by the size of the hash table the primitive's operator builds
                            (OpEstimate::table_bytes, the bench writes it per suboperator); "miss": the rows whose
                            key is not in the table (the plans joinmiss_<b>, semimiss_<b>)
  filter_base_nanos, filter_miss_nanos
                            filter suboperators: base + miss * b(q) per input row
                            (b(q): the miss curve of the base profile if it has one, else the built-in one)
  compiled_filter_ratio, compiled_row_nanos, compiled_memory_ratio
                            compiled code: a filter's cost relative to the interpreted one, the cost of the loop
                            per input row of the pipeline, the wait for the memory relative to the interpreted one
  simd_agg_row_nanos, simd_agg_cell_nanos
                            SIMD aggregation: cost per row of the aggregation, base + per cell (groups x states)
  task <kind> <bytes> <seconds>
                            runtime task between two pipelines (build: a join's hash table, merge: the tables of
                            an aggregation's workers), wall time with all workers by the size of the hash table
  compile_base_seconds, compile_seconds_per_subop, compile_seconds_per_fragment,
  compile_seconds_per_simd_subop, compile_simd_agg_seconds, compile_seconds_per_simd_agg_cell
                            compilation of a pipeline, linear in what the JIT compiler gets (JitWork in
                            MachineProfile.h; the bench writes it per pipeline), least squares

Interpreted costs (CPU time of one worker). An instance is one suboperator of one pipeline, medians over the
repetitions:
  t(instance)       = profiled time - calls * profiling overhead per call
                      (one value: the median over the pipelines of >= 20 ms of (profiled - plain wall) / calls)
  nanos_per_call    = median of t / calls over the instances with < 1 row per call (>= 1000 calls)
  cost per row      = (t - calls * nanos_per_call) / rows; instances with >= 32 rows per call, >= 100 calls and
                      at least a tenth of the rows of the primitive's largest instance
  memory            = median over the instances that read table columns first (first_read_bytes of the bench) of
                      (cost per row - cost of an instance of the same primitive that reads none) / bytes
  primitive         = median over its instances that read no table column first: the rows are in the cache.
                      A primitive without such an instance: median of (cost per row - memory * first_read_bytes).
                      (The wait for the memory partly hides behind other work, so that is a lower estimate.)
  table curve       = per table size the mean over those instances, weighted by rows; a primitive gets a curve if
                      it was measured at >= 3 sizes and its largest point is >= 1.5 x its smallest. The curve of
                      an aggregate state falls first: with few groups the same state is updated row after row.
                      The plans whose probe keys are not in the table give the miss curve, the other plans (every
                      key is in the table) the curve itself; a size or a primitive without a miss point: the same.
  chain             = an aggregate state: median over the aggregations without keys (dominant = 1 in the bench's
                      output, OpEstimate::dominant). Its primitive cost and curve then come from the instances
                      with dominant <= 0.1 (many groups); kept if it is >= 1.2 x the largest of those.
                      The instances in between (4 to 8 groups) only check max(primitive, dominant * chain).
  filter            = least squares of (cost per input row - memory of the passed column) on b(q)

Compiled costs (backend rof_simd_auto_fs_agg, pipeline time = wall - compilation stall - fixed pipeline time).
A primitive cannot be timed inside a compiled pipeline, so the compiled CPU time of the pipelines (>= 5 ms
interpreted, no SIMD aggregation) is fitted to their interpreted costs, least squares on the relative error with
coefficients >= 0:
  compiled = ratio[class] * interpreted row cost of the primitives of the class   (calls excluded)
             + compiled_memory_ratio * wait for the memory + compiled_row_nanos * input rows of the pipeline
Classes by suboperator id: filter (Column*), expr (expr_*, runtime_expr_*), string (those on strings: the
comparison is the same code in both), state (agg_state*), key (key_*), runtime (rt_fct_*: the same code in both);
any other primitive keeps its interpreted cost.
The compiled cost of a primitive is ratio[its class] * its interpreted cost (points of a table curve and chain
alike).
SIMD aggregation (pipelines with simd_agg_cells > 0): the suboperators of the aggregation (those with a hash table
size) are replaced, the rest and the wait for the memory cost as fitted; what remains of the compiled time, per
input row of the aggregation, is fitted to simd_agg_row_nanos + cells * simd_agg_cell_nanos.

Runtime tasks (the columns runtime_st_us, runtime_mt_us, task and task_bytes of the pipelines files; the task is the
same code in every backend, taken from the two backends that estimate the plan): per kind and table size the median
wall time over the plans and repetitions, made monotone in the size (running maximum; a point that adds nothing is
dropped). The plans cover the join builds on the dimension tables and the merges of the aggregations by group
count; in every merge each worker holds every group.

Usage: make_general_profile.py <base profile> <out profile> <threads> <run dir> <sf label>"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from make_pruning_profile import branch_miss_rate, is_filter

MIN_ROWS_PER_CALL = 32
COMPILE_KEYS = ['compile_base_seconds', 'compile_seconds_per_subop', 'compile_seconds_per_fragment', 'compile_seconds_per_simd_subop', 'compile_simd_agg_seconds', 'compile_seconds_per_simd_agg_cell']
CACHE_LINE = 64.0


def read_base(path):
    base = {}
    for line in open(path):
        f = line.split()
        if len(f) == 2 and not line.startswith('#'):
            base[f[0]] = float(f[1])
    return base


def read_branch_curve(path):
    """The measured i.i.d. miss curve of the base profile (`branch_miss <q> <misses>`, MachineProfile::calibrate since
    2026-12-12); None for an older base profile, which then uses the built-in curve of make_pruning_profile."""
    points = sorted((float(f[1]), float(f[2])) for f in (line.split() for line in open(path)) if len(f) == 3 and f[0] == 'branch_miss')
    return points or None


CLASSES = ['filter', 'expr', 'string', 'state', 'key', 'runtime']


def primitive_class(pid):
    """Class of a suboperator id for the compiled cost fit."""
    if pid.startswith('Column'):
        return 'filter'
    if pid.startswith('expr_') or pid.startswith('runtime_expr_'):
        # A string predicate calls the same comparison code in both.
        return 'string' if 'String' in pid else 'expr'
    if pid.startswith('agg_state'):
        return 'state'
    if pid.startswith('key_'):
        return 'key'
    if pid.startswith('rt_fct_'):
        return 'runtime'
    return 'other'


def nnls(x, y):
    """Least squares with coefficients >= 0: drop the most negative coefficient until none is left."""
    columns, coef = list(range(x.shape[1])), np.zeros(x.shape[1])
    while columns:
        c = np.linalg.lstsq(x[:, columns], y, rcond=None)[0]
        if (c >= 0).all():
            coef[columns] = c
            break
        columns.pop(int(np.argmin(c)))
    return coef


def by_table_size(d):
    """Mean cost per row (rows in the cache) of the instances per table size, weighted by rows."""
    sized = d[d.table_bytes > 0].assign(w=lambda x: x.c_cache * x.rows).groupby('table_bytes').agg(w=('w', 'sum'), rows=('rows', 'sum'))
    return sized.w / sized.rows


def main():
    base_path, out, threads, run, sf = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
    base = read_base(base_path)
    overhead_ns = base['pipeline_overhead_seconds'] * 1e9
    s = pd.read_csv(f'{run}/subops_inkfuse_interpreted_prof_{sf}.csv')
    s['rows'] = np.where(s.rows_in > 0, s.rows_in, s.rows_out)
    key = ['query', 'pipeline']
    wall = pd.read_csv(f'{run}/pipelines_inkfuse_interpreted_{sf}.csv').groupby(key).wall_us.median() * 1e3
    wallp = pd.read_csv(f'{run}/pipelines_inkfuse_interpreted_prof_{sf}.csv').groupby(key).wall_us.median() * 1e3
    comp = pd.read_csv(f'{run}/pipelines_inkfuse_rof_simd_auto_fs_agg_{sf}.csv')
    comp['run_us'] = comp.wall_us - comp.codegen_us
    comp = comp.groupby(key).agg(run_ns=('run_us', lambda x: x.median() * 1e3), compile_s=('compile_us', lambda x: x.median() * 1e-6), subops=('subops', 'first'), fragments=('fragments', 'first'),
                                 simd_subops=('simd_subops', 'first'), simd_agg_cells=('simd_agg_cells', 'first'))

    # Instances. The profiling overhead per call from the pipelines that run long enough to show it.
    m = s.groupby(key + ['subop']).agg(id=('id', 'first'), calls=('calls', 'median'), rows=('rows', 'median'), rows_in=('rows_in', 'median'), rows_out=('rows_out', 'median'), nanos=('nanos', 'median'),
                                       table_bytes=('table_bytes', 'max'), first_read=('first_read_bytes', 'max'), dominant=('dominant', 'max')).reset_index()
    calls = m.groupby(key).calls.sum()
    long = wall[wall >= 20e6].index
    prof_call = float(((wallp - wall) * threads / calls).loc[long].clip(lower=0).median())
    m['t'] = (m.nanos - m.calls * prof_call).clip(lower=0)
    few = m[(m.rows / m.calls < 1) & (m.calls >= 1000)]
    c_call = float((few.t / few.calls).median())
    m['c_row'] = ((m.t - m.calls * c_call) / m.rows.clip(lower=1)).clip(lower=0)
    m['use'] = (m.rows / m.calls >= MIN_ROWS_PER_CALL) & (m.calls >= 100) & (m.rows >= 0.1 * m.groupby('id').rows.transform('max'))
    m['filter'] = is_filter(m.id)
    # The plans whose probe keys are not in the join's table.
    m['miss'] = m['query'].str.contains('miss_')

    # Memory: the first reader of table columns against an instance of the same primitive that reads none.
    p = m[m.use & ~m['filter']]
    warm = p[p.first_read == 0].groupby('id').c_row.median()
    cold = p[(p.first_read > 0) & p.id.isin(warm.index)]
    per_byte = (cold.c_row - cold.id.map(warm)) / cold.first_read
    c_byte = max(0.0, float(per_byte.median()))
    # Bytes per row an instance waits for: a filter's suboperator reads the rows that pass, a cache line each at most.
    q = (m.rows_out / m.rows_in.clip(lower=1)).clip(upper=1)
    m['read_bytes'] = np.where(m['filter'], np.minimum(m.first_read, CACHE_LINE * q), m.first_read)
    m['c_cache'] = (m.c_row - c_byte * m.read_bytes).clip(lower=0)

    # Filters: least squares over the branch miss rate of the pass rate.
    f = m[m['filter'] & m.use].copy()
    curve = read_branch_curve(base_path)
    miss_rate = (lambda q: float(np.interp(q, [x for x, _ in curve], [y for _, y in curve]))) if curve else branch_miss_rate
    f['b'] = (f.rows_out / f.rows_in.clip(lower=1)).clip(upper=1).map(miss_rate)
    filter_miss, filter_base = np.polyfit(f.b.values, f.c_cache.values, 1)
    filter_base, filter_miss = max(0.0, float(filter_base)), max(0.0, float(filter_miss))
    filter_resid = f.c_cache.values - (filter_base + filter_miss * f.b.values)

    # Primitives: a table curve or one cost, from the instances with the rows in the cache where there are any.
    p = m[m.use & ~m['filter']]
    curves, miss_curves, prims, chains, derived = {}, {}, {}, {}, []
    for pid, d in p.groupby('id'):
        if (d.first_read == 0).any():
            d = d[d.first_read == 0]
        else:
            derived.append(pid)
        # An aggregate state: the chain from the aggregations without keys, the primitive from many groups.
        if (d.dominant >= 0.99).any() and (d.dominant <= 0.1).any():
            chains[pid] = float(d[d.dominant >= 0.99].c_cache.median())
            d = d[d.dominant <= 0.1]
        absent = d[d.miss]
        if (~d.miss).any():
            d = d[~d.miss]
        fit = by_table_size(d)
        if len(fit) >= 3 and fit.max() >= 1.5 * max(fit.min(), 1e-3):
            curves[pid] = fit
            miss_curves[pid] = by_table_size(absent)
        else:
            prims[pid] = float(d.c_cache.median())

    lowest = {pid: float(curves[pid].min()) if pid in curves else prims[pid] for pid in chains}
    chains = {pid: v for pid, v in chains.items() if v >= 1.2 * (float(curves[pid].max()) if pid in curves else prims[pid])}
    # The instances between many groups and one: the model against the measurement.
    mid = p[p.id.isin(chains.keys()) & (p.dominant > 0.1) & (p.dominant < 0.99) & (p.first_read == 0)].copy()
    mid['model'] = [max(float(np.interp(np.log2(max(b, 1.0)), np.log2(curves[i].index.values), curves[i].values)) if i in curves else prims[i], x * chains[i])
                    for i, b, x in zip(mid.id, mid.table_bytes, mid.dominant)]

    # Compiled pipelines: CPU nanos of all workers, fitted to the interpreted row costs by class.
    m['row_ns'] = (m.t - m.calls * c_call).clip(lower=0)
    m['mem_ns'] = (c_byte * m.read_bytes * m.rows).clip(upper=m.row_ns)
    m['cpu_ns'] = m.row_ns - m.mem_ns
    m['cls'] = m.id.map(primitive_class)
    features = ['memory'] + CLASSES + ['rows']

    def class_sums(d):
        sums = d.pivot_table(index=key, columns='cls', values='cpu_ns', aggfunc='sum').reindex(columns=CLASSES + ['other']).fillna(0.0)
        sums['memory'] = d.groupby(key).mem_ns.sum()
        return sums

    pipes = pd.DataFrame({'interp_ns': (wall - overhead_ns).clip(lower=0) * threads, 'comp_ns': (comp.run_ns - overhead_ns).clip(lower=0) * threads, 'cells': comp.simd_agg_cells})
    pipes['rows'] = m.groupby(key).rows.max()
    # Only pipelines with real work: 5 ms interpreted on all workers.
    work = pipes[pipes.interp_ns >= 5e6 * threads]
    plain = work[work.cells == 0].join(class_sums(m)).fillna(0.0)
    target = (plain.comp_ns - plain.other).values
    ok = target > 0
    ratio = dict(zip(features, nnls(plain[features].values[ok] / target[ok, None], np.ones(ok.sum()))))
    plain_fit = (plain[features] * pd.Series(ratio)).sum(axis=1) + plain.other
    # SIMD aggregation: the aggregation's suboperators are replaced, the rest costs as fitted.
    simd = work[work.cells > 0].join(class_sums(m[m.table_bytes <= 0]).drop(columns='memory')).fillna(0.0)
    simd['memory'] = m.groupby(key).mem_ns.sum()
    simd['agg_rows'] = m[m.table_bytes > 0].groupby(key).rows.max()
    simd_agg = np.zeros(2)
    if len(simd):
        rest = (simd[features] * pd.Series(ratio)).sum(axis=1) + simd.other
        design = np.column_stack([simd.agg_rows.values, (simd.agg_rows * simd.cells).values])
        simd_agg = nnls(design[:, :1 if simd.cells.nunique() < 2 else 2], (simd.comp_ns - rest).clip(lower=0).values)
        simd_agg = np.append(simd_agg, 0.0)[:2]
        simd_fit = rest + simd.agg_rows * (simd_agg[0] + simd_agg[1] * simd.cells)

    def compiled_cost(pid, nanos):
        return nanos * ratio.get(primitive_class(pid), 1.0)

    # Compilation: least squares over all pipelines of the compiled backend.
    c = comp[comp.compile_s > 0]
    design = np.column_stack([np.ones(len(c)), c.subops.values, (c.fragments.values - 1).clip(min=0), c.simd_subops.values, (c.simd_agg_cells.values > 0).astype(float), c.simd_agg_cells.values]).astype(float)
    # A column the run does not vary (no SIMD aggregation, one size of it) keeps the coefficient 0.
    use = [k for k in range(design.shape[1]) if k == 0 or len(np.unique(design[:, k])) > (2 if k == 5 else 1)]
    compile_coef = np.zeros(design.shape[1])
    compile_coef[use] = np.linalg.lstsq(design[:, use], c.compile_s.values, rcond=None)[0]
    resid = c.compile_s.values - design @ compile_coef

    # Runtime tasks: wall time by kind and table size. Per plan the median over the repetitions of both backends.
    tasks = pd.concat(pd.read_csv(f'{run}/pipelines_inkfuse_{b}_{sf}.csv') for b in ['interpreted_prof', 'rof_simd_auto_fs_agg'])
    tasks = tasks[tasks.task.notna() & (tasks.task_bytes > 0)]
    tasks = tasks.assign(seconds=(tasks.runtime_st_us + tasks.runtime_mt_us) * 1e-6, st=tasks.runtime_st_us * 1e-6)
    per_plan = tasks.groupby(['task', 'task_bytes', 'query', 'pipeline'])[['seconds', 'st']].median()
    task_points = per_plan.groupby(['task', 'task_bytes']).agg(seconds=('seconds', 'median'), st=('st', 'median'), plans=('seconds', 'size'), lo=('seconds', 'min'), hi=('seconds', 'max'))
    # A task on a larger table takes at least as long: the small tables only show the fixed cost and its noise.
    # Keep the running maximum, and of the points it levels only the first.
    task_points['seconds'] = task_points.groupby(level=0).seconds.cummax()
    task_points = task_points[task_points.groupby(level=0).seconds.transform(lambda x: x.ne(x.shift()))]

    with open(out, 'w') as o:
        o.write(open(base_path).read().rstrip('\n') + '\n')
        o.write(f'# Primitive and compilation costs from the calibration workload {run} (scripts/make_general_profile.py)\n')
        o.write(f'nanos_per_call {c_call:.2f}\n')
        o.write(f'memory_nanos_per_byte {c_byte:.4f}\n')
        o.write(f'filter_base_nanos {filter_base:.4f}\n')
        o.write(f'filter_miss_nanos {filter_miss:.4f}\n')
        for pid in sorted(prims):
            o.write(f'prim {pid} {prims[pid]:.4f} {compiled_cost(pid, prims[pid]):.4f}\n')
        for pid in sorted(chains):
            o.write(f'chain {pid} {chains[pid]:.4f} {compiled_cost(pid, chains[pid]):.4f}\n')
        for pid in sorted(curves):
            for b, v in curves[pid].items():
                miss = float(miss_curves[pid].get(b, v))
                o.write(f'ht {pid} {b:.0f} {v:.4f} {compiled_cost(pid, v):.4f} {miss:.4f} {compiled_cost(pid, miss):.4f}\n')
        o.write(f'compiled_filter_ratio {ratio["filter"]:.4f}\n')
        o.write(f'compiled_row_nanos {ratio["rows"]:.4f}\n')
        o.write(f'compiled_memory_ratio {ratio["memory"]:.4f}\n')
        o.write(f'simd_agg_row_nanos {simd_agg[0]:.4f}\n')
        o.write(f'simd_agg_cell_nanos {simd_agg[1]:.4f}\n')
        for name, value in zip(COMPILE_KEYS, compile_coef):
            o.write(f'{name} {value:.6f}\n')
        for (kind, b), v in task_points.seconds.items():
            o.write(f'task {kind} {b:.0f} {v:.6f}\n')

    print(f'profiling overhead {prof_call:.1f} ns per call ({len(long)} pipelines of >= 20 ms)')
    print(f'nanos_per_call {c_call:.1f} ns ({len(few)} instances with < 1 row per call)')
    print(f'memory {c_byte:.4f} ns per byte: {len(cold)} first readers with a cached instance of the same primitive, quartiles {per_byte.quantile(0.25):.4f} / {per_byte.quantile(0.75):.4f}'
          f' (all workers at the bandwidth: {threads / base["bytes_per_second"] * 1e9:.4f})')
    print(f'{len(prims)} primitive costs, {len(curves)} table curves: ' + ', '.join(sorted(curves)))
    print(f'no instance with the rows in the cache ({len(derived)}): ' + ', '.join(derived))
    for pid in sorted(curves):
        print(f'  {pid}: ' + '  '.join(f'{b / 1024:.0f} KiB {v:.2f} ns' for b, v in curves[pid].items()))
        if len(miss_curves[pid]):
            print('    miss: ' + '  '.join(f'{b / 1024:.0f} KiB {v:.2f} ns' for b, v in miss_curves[pid].items()))
    print('chains: ' + '  '.join(f'{pid} {v:.2f} ns' for pid, v in sorted(chains.items())))
    if len(mid):
        print(f'  {len(mid)} instances with 0.1 < dominant < 0.99: measured / max(primitive, dominant * chain) = ' + '  '.join(f'{c:.2f}/{v:.2f} (d {x:.2f})' for c, v, x in zip(mid.c_cache, mid.model, mid.dominant)))
    print(f'filter: {filter_base:.2f} + {filter_miss:.2f} * b(q) ns per input row, {len(f)} filter instances, residual mean abs {np.abs(filter_resid).mean():.2f} ns, max {np.abs(filter_resid).max():.2f} ns')
    r = (plain_fit / plain.comp_ns)[plain.comp_ns > 0]
    print('compiled code: ' + '  '.join(f'{name} {value:.3f}' for name, value in ratio.items()) + ' (rows: ns per input row; the others relative to the interpreted cost)')
    print(f'  {len(r)} pipelines, fit / measured: geomean {np.exp(np.log(r).mean()):.2f}, min {r.min():.2f} ({r.idxmin()[0]}), max {r.max():.2f} ({r.idxmax()[0]}), within 0.8 .. 1.25: {((r >= 0.8) & (r <= 1.25)).mean() * 100:.0f} %')
    if len(simd):
        print(f'SIMD aggregation: {simd_agg[0]:.2f} + {simd_agg[1]:.3f} * cells ns per row; fit / measured: ' + '  '.join(f'{q} ({int(c)} cells) {v:.2f}' for (q, _), c, v in zip(simd.index, simd.cells, simd_fit / simd.comp_ns)))
    print('compile ms = ' + ' + '.join(f'{v * 1e3:.3f} * {n}' for n, v in zip(['1', 'suboperators', '(fragments - 1)', 'SIMD suboperators', '[SIMD aggregation]', 'SIMD aggregation cells'], compile_coef)))
    print(f'  {len(c)} pipelines, residual mean abs {np.abs(resid).mean() * 1e3:.1f} ms, max {np.abs(resid).max() * 1e3:.1f} ms')
    for kind in task_points.index.get_level_values(0).unique():
        print(f'runtime task {kind} (table size: ms, single-threaded part, plans, min - max over the plans):')
        for b, row in task_points.loc[kind].iterrows():
            print(f'  {b / 1024:9.0f} KiB {row.seconds * 1e3:8.2f} ms  st {row.st * 1e3:8.2f}  {int(row.plans):2d} plans  {row.lo * 1e3:.2f} - {row.hi * 1e3:.2f}')


if __name__ == '__main__':
    main()
