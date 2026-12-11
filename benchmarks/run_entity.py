"""Entity-level many-to-many acceptance protocol (adc-021 iteration 3).

Fixed predeclared workload from :mod:`benchmarks.fixtures`:
  seed 121 -> 512 images (dim 8), 768 texts (dim 6), 1536 association records
  (which canonicalize to 1534 unique positive edges: two cross-block edges are
  exact resends).
Model: State.fresh(8, 6, hidden=32, embedding=16, seed=21); three real spawn
processes; the entity encoding owner table is an explicit input (deterministic
round-robin over canonical ids).

Protocol: one warmup complete update on a disposable state (process launch and
first-step setup excluded from measured rounds), then five consecutive complete
updates on a lock-stepped distributed / complete-entity-reference pair.  The
first three measured rounds are the delivered continuous trajectory: every
parameter, both Adam moment sets (m/v) and the step number, plus the trainable
log-temperature state and all parameter/temperature gradients.

Memory: each worker traces allocations from after its step input and model are
received until its parameter gradient has been sent (the baseline
worker_traced_peak_bytes window); the parent traces from the training-call
start through new-state formation, including every exchange staging buffer.
The fixed envelope is 25,680,464 bytes per process.

The script asserts the 1e-11 complete-set equivalence and the memory envelope,
writes benchmarks/entity_acceptance.json and prints a summary.
"""
import os

# Single-threaded numerical backend must be chosen before NumPy/BLAS load.
for _name in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS',
              'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import json
import platform
import resource
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from benchmarks.fixtures import entity_graph  # noqa: E402
from contrastive.entity import build_entity_graph  # noqa: E402
from contrastive.entity_engine import EntityTrainer, reference_entity  # noqa: E402
from contrastive.state import State  # noqa: E402

CAP_BYTES = 25_680_464
DATA_SEED = 121
MODEL_SEED = 21
LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED = 8, 6, 32, 16
WORLD = 3
WARMUP_ROUNDS = 1
MEASURED_ROUNDS = 5
TRAJECTORY_STEPS = 3
ABS_TOL = 1e-11
COUNTS = [512, 512, 512]  # raw record shards over the 1536 records


def build_input_owners(graph, world=WORLD):
    """Explicit input-given owner table: balanced round-robin by canonical id."""
    owners = {}
    for i, eid in enumerate(graph.left_ids):
        owners[('left', eid)] = i % world
    for i, eid in enumerate(graph.right_ids):
        owners[('right', eid)] = i % world
    return owners


def state_payload(state):
    return {
        'step': int(state.step),
        'log_scale': float(state.log_scale),
        'scale_m': float(state.scale_m),
        'scale_v': float(state.scale_v),
        'lr': float(state.lr), 'beta1': float(state.beta1),
        'beta2': float(state.beta2), 'epsilon': float(state.epsilon),
        'params': {k: v.tolist() for k, v in state.params.items()},
        'm': {k: v.tolist() for k, v in state.m.items()},
        'v': {k: v.tolist() for k, v in state.v.items()},
    }


def gradient_payload(report):
    return {
        'scale_gradient': float(report['scale_gradient']),
        'scale_gradient_left_to_right': float(report['scale_gradient_left_to_right']),
        'scale_gradient_right_to_left': float(report['scale_gradient_right_to_left']),
        'params': {k: g.tolist() for k, g in report['gradients'].items()},
    }


def max_state_diff(got, ref):
    param = max(float(np.max(np.abs(got.params[k] - ref.params[k]))) for k in got.params)
    mom_m = max(float(np.max(np.abs(got.m[k] - ref.m[k]))) for k in got.params)
    mom_v = max(float(np.max(np.abs(got.v[k] - ref.v[k]))) for k in got.params)
    scale = max(abs(got.log_scale - ref.log_scale),
                abs(got.scale_m - ref.scale_m), abs(got.scale_v - ref.scale_v))
    return {'params': param, 'm': mom_m, 'v': mom_v, 'temperature': scale,
            'overall': max(param, mom_m, mom_v, scale)}


def run_acceptance():
    records = entity_graph()
    graph = build_entity_graph(records, world=WORLD)
    owners = build_input_owners(graph)
    # Sanity-check the fixed workload shape called out by the task.
    assert len(records) == 1536
    assert (graph.n_left, graph.n_right) == (512, 768)
    assert graph.n_edges == 1534
    assert graph.n_left_anchors == 512 and graph.n_right_anchors == 768
    assert sum(COUNTS) == len(records) == 1536

    state_d = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=MODEL_SEED)
    state_r = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=MODEL_SEED)
    assert state_d.fingerprint() == state_r.fingerprint()

    rounds = []
    trajectory = []
    assertions = {'tolerance': ABS_TOL, 'cap_bytes': CAP_BYTES, 'checks': []}

    with EntityTrainer(world=WORLD, timeout=120.0) as trainer:
        # ---- one warmup complete update on a disposable identical state ----
        warm = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=MODEL_SEED)
        warm_state, warm_report = trainer.step(warm, records, counts=COUNTS, owners=owners)
        assertions['checks'].append({
            'name': 'warmup_three_distinct_pids',
            'passed': len(set(warm_report['worker_pids'])) == WORLD,
            'detail': {'pids': warm_report['worker_pids'],
                       'worker_peaks': warm_report['worker_traced_peak_bytes']}})

        for rnd in range(1, MEASURED_ROUNDS + 1):
            # Complete-entity-set oracle advances in lockstep from the same seed.
            state_r, ref_report = reference_entity(state_r, graph)

            tracemalloc.start()
            wall_started = time.perf_counter()
            state_d, report = trainer.step(state_d, records, counts=COUNTS, owners=owners)
            wall_seconds = time.perf_counter() - wall_started
            _, parent_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            diff = max_state_diff(state_d, state_r)
            grad_diff = max(float(np.max(np.abs(report['gradients'][k]
                                               - ref_report['gradients'][k])))
                            for k in state_d.params)
            loss_diff_lr = abs(report['loss_left_to_right']
                               - ref_report['loss_left_to_right'])
            loss_diff_rl = abs(report['loss_right_to_left']
                               - ref_report['loss_right_to_left'])
            worker_peaks = [int(p) for p in report['worker_traced_peak_bytes']]
            worker_peak_max = max(worker_peaks)
            memory_ok = worker_peak_max <= CAP_BYTES and int(parent_peak) <= CAP_BYTES
            equiv_ok = diff['overall'] <= ABS_TOL and grad_diff <= ABS_TOL \
                and max(loss_diff_lr, loss_diff_rl) <= ABS_TOL

            round_entry = {
                'round': rnd,
                'step': int(state_d.step),
                'wall_seconds': wall_seconds,
                'engine_seconds': report['seconds'],
                'loss_left_to_right': report['loss_left_to_right'],
                'loss_right_to_left': report['loss_right_to_left'],
                'loss': report['loss'],
                'reference_loss_left_to_right': ref_report['loss_left_to_right'],
                'reference_loss_right_to_left': ref_report['loss_right_to_left'],
                'reference_loss': ref_report['loss'],
                'loss_abs_diff': {'left_to_right': loss_diff_lr,
                                  'right_to_left': loss_diff_rl},
                'scale_gradient': report['scale_gradient'],
                'reference_scale_gradient': ref_report['scale_gradient'],
                'gradient_max_abs_diff': grad_diff,
                'state_max_abs_diff': diff,
                'equivalence_within_1e-11': bool(equiv_ok),
                'worker_pids': report['worker_pids'],
                'worker_traced_peak_bytes': worker_peaks,
                'worker_peak_max_bytes': worker_peak_max,
                'parent_traced_peak_bytes': int(parent_peak),
                'memory_envelope_ok': bool(memory_ok),
                'wire_bytes_sent': report['wire_bytes_sent'],
                'counts': report['counts'],
                'entity_owners': report['entity_owners'],
                'graph_fingerprint': report['graph_fingerprint'],
            }
            rounds.append(round_entry)

            if rnd <= TRAJECTORY_STEPS:
                trajectory.append({
                    'step': int(state_d.step),
                    'state': state_payload(state_d),
                    'reference_state_fingerprint': state_r.fingerprint(),
                    'gradients': gradient_payload(report),
                    'directional_losses': {
                        'left_to_right': report['loss_left_to_right'],
                        'right_to_left': report['loss_right_to_left'],
                        'combined': report['loss']},
                })

            assertions['checks'].append({
                'name': 'round_%d_equivalence_and_memory' % rnd,
                'passed': bool(equiv_ok and memory_ok),
                'detail': {'state_overall_diff': diff['overall'],
                           'gradient_diff': grad_diff,
                           'worker_peak_max': worker_peak_max,
                           'parent_peak': int(parent_peak)}})

        # ---- distribution invariance spot checks (not part of the 5 rounds) ----
        invariance = []
        fresh_a = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=MODEL_SEED)
        ref_a = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=MODEL_SEED)
        ref_a, ref_a_report = reference_entity(ref_a, graph)
        # all records on rank 1, other shards empty; owners empty -> default route
        got_a, rep_a = trainer.step(fresh_a, records, counts=[0, 1536, 0], owners={})
        diff_a = max(float(np.max(np.abs(got_a.params[k] - ref_a.params[k])))
                     for k in got_a.params)
        invariance.append({
            'name': 'empty_shards_all_records_rank1_empty_owners',
            'counts': [0, 1536, 0], 'owners': {},
            'graph_fingerprint_matches_canonical_default':
                rep_a['graph_fingerprint'] == graph.fingerprint(),
            'max_param_diff_vs_reference': diff_a,
            'loss': rep_a['loss'], 'reference_loss': ref_a_report['loss'],
            'loss_abs_diff': abs(rep_a['loss'] - ref_a_report['loss']),
            'worker_peaks': rep_a['worker_traced_peak_bytes'],
            'passed': bool(diff_a <= ABS_TOL
                           and rep_a['graph_fingerprint'] == graph.fingerprint()
                           and max(rep_a['worker_traced_peak_bytes']) <= CAP_BYTES),
        })

        # reordered records plus a redelivered existing edge record; same explicit
        # owner table as the measured rounds, different raw shard sizes.
        rng = np.random.default_rng(121)
        shuffled = records[:]
        rng.shuffle(shuffled)
        shuffled = shuffled + [records[0]]
        fresh_b = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=MODEL_SEED)
        ref_b = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=MODEL_SEED)
        ref_b, _ = reference_entity(ref_b, graph)
        got_b, rep_b = trainer.step(fresh_b, shuffled, counts=[513, 512, 512],
                                    owners=owners)
        diff_b = max(float(np.max(np.abs(got_b.params[k] - ref_b.params[k])))
                     for k in got_b.params)
        invariance.append({
            'name': 'reordered_records_with_redelivered_edge',
            'record_count': len(shuffled), 'counts': [513, 512, 512],
            'graph_fingerprint_matches_measured_owner_graph':
                rep_b['graph_fingerprint'] == rounds[0]['graph_fingerprint'],
            'loss_vs_fresh_reference': abs(rep_b['loss'] - rounds[0]['reference_loss']),
            'max_param_diff_vs_reference': diff_b,
            'loss': rep_b['loss'],
            'worker_peaks': rep_b['worker_traced_peak_bytes'],
            'passed': bool(diff_b <= ABS_TOL
                           and rep_b['graph_fingerprint'] == rounds[0]['graph_fingerprint']
                           and max(rep_b['worker_traced_peak_bytes']) <= CAP_BYTES),
        })

    all_equiv = all(r['equivalence_within_1e-11'] for r in rounds)
    all_mem = all(r['memory_envelope_ok'] for r in rounds)
    all_invariance = all(x['passed'] for x in invariance)
    max_overall_diff = max(r['state_max_abs_diff']['overall'] for r in rounds)
    max_worker_peak = max(r['worker_peak_max_bytes'] for r in rounds)
    max_parent_peak = max(r['parent_traced_peak_bytes'] for r in rounds)
    assertions['all_passed'] = bool(
        all_equiv and all_mem and all_invariance
        and all(c['passed'] for c in assertions['checks']))
    assertions['max_state_abs_diff'] = max_overall_diff
    assertions['max_worker_traced_peak_bytes'] = max_worker_peak
    assertions['max_parent_traced_peak_bytes'] = max_parent_peak
    assertions['memory_cap_bytes'] = CAP_BYTES

    report = {
        'title': 'entity-level many-to-many pairing acceptance (adc-021 iteration 3)',
        'protocol': {
            'data_seed': DATA_SEED, 'model_seed': MODEL_SEED,
            'left_entities': 512, 'right_entities': 768, 'records': 1536,
            'canonical_unique_edges': graph.n_edges,
            'left_dim': LEFT_DIM, 'right_dim': RIGHT_DIM,
            'hidden': HIDDEN, 'embedding': EMBED, 'world': WORLD,
            'counts': COUNTS, 'owners_mode': 'explicit_round_robin_canonical',
            'warmup_updates': WARMUP_ROUNDS, 'measured_updates': MEASURED_ROUNDS,
            'trajectory_steps_delivered': TRAJECTORY_STEPS,
            'abs_tolerance': ABS_TOL,
            'thread_env': {k: os.environ.get(k) for k in
                           ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                            'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
            'python': sys.version, 'numpy': np.__version__,
            'platform': platform.platform(),
            'parent_maxrss_native_units': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        'summary': {
            'all_checks_passed': assertions['all_passed'],
            'max_state_abs_diff': max_overall_diff,
            'max_gradient_abs_diff': max(r['gradient_max_abs_diff'] for r in rounds),
            'max_worker_traced_peak_bytes': max_worker_peak,
            'max_parent_traced_peak_bytes': max_parent_peak,
            'memory_cap_bytes': CAP_BYTES,
            'worker_peak_median_bytes': statistics.median(
                r['worker_peak_max_bytes'] for r in rounds),
            'wall_seconds_median': statistics.median(r['wall_seconds'] for r in rounds),
            'engine_seconds_median': statistics.median(r['engine_seconds'] for r in rounds),
            'loss_trajectory': [r['loss'] for r in rounds],
            'loss_left_to_right_trajectory': [r['loss_left_to_right'] for r in rounds],
            'loss_right_to_left_trajectory': [r['loss_right_to_left'] for r in rounds],
            'scale_trajectory': [trajectory[i]['state']['log_scale'] for i in range(TRAJECTORY_STEPS)],
            'step_trajectory': [trajectory[i]['state']['step'] for i in range(TRAJECTORY_STEPS)],
        },
        'rounds': rounds,
        'trajectory_three_steps': trajectory,
        'invariance_checks': invariance,
        'assertions': assertions,
    }
    return report


def main():
    report = run_acceptance()
    out_path = ROOT / 'benchmarks' / 'entity_acceptance.json'
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    s = report['summary']
    print(json.dumps({
        'all_checks_passed': s['all_checks_passed'],
        'max_state_abs_diff': s['max_state_abs_diff'],
        'max_gradient_abs_diff': s['max_gradient_abs_diff'],
        'memory_cap_bytes': s['memory_cap_bytes'],
        'max_worker_traced_peak_bytes': s['max_worker_traced_peak_bytes'],
        'max_parent_traced_peak_bytes': s['max_parent_traced_peak_bytes'],
        'worker_peak_median_bytes': s['worker_peak_median_bytes'],
        'wall_seconds_median': s['wall_seconds_median'],
        'loss_trajectory': s['loss_trajectory'],
        'loss_left_to_right_trajectory': s['loss_left_to_right_trajectory'],
        'loss_right_to_left_trajectory': s['loss_right_to_left_trajectory'],
        'scale_trajectory': s['scale_trajectory'],
        'step_trajectory': s['step_trajectory'],
        'report_written': str(out_path),
    }, indent=2))
    if not report['assertions']['all_passed']:
        raise AssertionError('entity acceptance checks failed: %r'
                             % report['assertions']['checks'])


if __name__ == '__main__':
    main()
