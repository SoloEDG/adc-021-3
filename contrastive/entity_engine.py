"""Owner-routed distributed entity-level many-to-many training.

Protocol (same transport/session envelope as the occurrence baseline):

1. The parent canonicalizes the whole logical batch into an :class:`EntityGraph`
   (identity/edge dedup, vector/owner conflict checks) before touching workers.
2. Each process encodes ONLY the entities whose owner rank the input assigns to
   it; an entity appearing in several record shards is therefore encoded and
   back-propagated exactly once, by its owner.
3. Owners publish their canonical features; the parent assembles the full
   rectangular candidate matrices and broadcasts them together with the anchor
   plan for each rank.  Every direction scores against ALL unique opposite-side
   entities, never against a shard-local subset.
4. Each rank computes the directional entity objective for its owned anchors,
   returning global-shape feature derivatives.  The parent sums, equal-weight
   synthesizes the two directions and routes each feature-gradient row back to
   the entity's encoding owner; owners run the tower backward.
5. Parameter gradients converge at the parent and exactly one Adam commit is
   made.  Any protocol/worker failure discards the step and recycles workers;
   the input State is never mutated.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
import tracemalloc

import numpy as np

from .entity import build_entity_graph, entity_direction, EntityConflict, EntityGraph  # noqa: F401
from .gradients import parameter_sum
from .schedule import balanced, shard
from .state import commit
from .towers import encode, pullback
from .transport import Session, worker_receive


def _entity_worker(conn):
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                return
            step, phase, payload = msg
            if phase != 'start':
                raise RuntimeError('expected entity start frame')
            rank, part_records, params, scale, crash, owned = payload
            if crash:
                os._exit(23)
            tracemalloc.start()
            try:
                li, lx, ri, rx = owned
                li = np.asarray(li, dtype=np.int64)
                ri = np.asarray(ri, dtype=np.int64)
                lx = np.asarray(lx, dtype=np.float64)
                rx = np.asarray(rx, dtype=np.float64)
                dl = params['left_w1'].shape[0]
                dr = params['right_w1'].shape[0]
                if lx.ndim != 2 or lx.shape[1] != dl or rx.ndim != 2 or rx.shape[1] != dr:
                    raise ValueError('owned entity vector dimension differs from model')
                a, ca = encode(lx, params, 'left')
                b, cb = encode(rx, params, 'right')
                conn.send((step, 'features', (rank, li, a, ri, b, os.getpid())))

                global_feat = worker_receive(conn, step, 'global')
                aa, bb, plan = global_feat
                la, lp, ra, rp, n_left_anchors, n_right_anchors = plan
                n_left, width = aa.shape
                n_right = bb.shape[0]

                loss_lr = 0.0
                loss_rl = 0.0
                gs_lr = 0.0
                gs_rl = 0.0
                ga_lr = np.zeros((n_left, width), dtype=np.float64)
                gb_lr = np.zeros((n_right, width), dtype=np.float64)
                ga_rl = np.zeros((n_left, width), dtype=np.float64)
                gb_rl = np.zeros((n_right, width), dtype=np.float64)

                la_arr = np.asarray(la, dtype=np.int64)
                ra_arr = np.asarray(ra, dtype=np.int64)
                if la_arr.size:
                    share, anchor_grad, key_grad, gs = entity_direction(
                        aa, bb, la_arr, lp, int(n_left_anchors), scale)
                    loss_lr = share
                    gs_lr = gs
                    ga_lr[la_arr] = anchor_grad
                    gb_lr = key_grad
                if ra_arr.size:
                    share, anchor_grad, key_grad, gs = entity_direction(
                        bb, aa, ra_arr, rp, int(n_right_anchors), scale)
                    loss_rl = share
                    gs_rl = gs
                    gb_rl[ra_arr] = anchor_grad
                    ga_rl = key_grad

                conn.send((step, 'contribution',
                           (loss_lr, loss_rl, ga_lr, gb_lr, gs_lr,
                            ga_rl, gb_rl, gs_rl)))

                owned_grad = worker_receive(conn, step, 'owned_gradient')
                gal, gbr = owned_grad
                pg = pullback(np.asarray(gal, dtype=np.float64), ca, params, 'left')
                pg.update(pullback(np.asarray(gbr, dtype=np.float64), cb, params, 'right'))
                conn.send((step, 'parameter_gradient', pg))

                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                conn.send((step, 'allocation_peak', int(peak)))
                del (part_records, params, scale, owned, li, ri, lx, rx, a, b, ca, cb,
                     global_feat, aa, bb, plan, la, lp, ra, rp, la_arr, ra_arr,
                     ga_lr, gb_lr, ga_rl, gb_rl, owned_grad, gal, gbr, pg, peak, msg, payload)
            except BaseException:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                raise
    except (EOFError, BrokenPipeError):
        pass
    finally:
        conn.close()


def _validate_counts(counts, n_records: int, world: int):
    if counts is None:
        return balanced(n_records, world)
    if isinstance(counts, bool) or not isinstance(counts, (list, tuple)) or len(counts) != world:
        raise ValueError('one nonnegative record-shard count per worker is required')
    out = []
    for n in counts:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError('shard counts must be nonnegative integers')
        out.append(n)
    if sum(out) != n_records:
        raise ValueError('shard counts must cover every record once (sum=%d, records=%d)'
                         % (sum(out), n_records))
    return out


class EntityTrainer:
    """Multi-process entity-level trainer with explicit entity owners."""

    def __init__(self, world: int = 3, timeout: float = 30.0):
        if not isinstance(world, int) or isinstance(world, bool) or world < 1:
            raise ValueError('world must be a positive integer')
        self.world = world
        self.timeout = timeout
        self._counter = 0
        self._workers = []
        self._connections = []

    def _start(self):
        context = mp.get_context('spawn')
        for _ in range(self.world):
            parent, child = context.Pipe()
            proc = context.Process(target=_entity_worker, args=(child,), daemon=True)
            proc.start()
            child.close()
            self._workers.append(proc)
            self._connections.append(parent)

    def close(self):
        for proc in self._workers:
            if proc.is_alive():
                proc.terminate()
        for conn in self._connections:
            conn.close()
        for proc in self._workers:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self._workers = []
        self._connections = []

    def __enter__(self):
        self._start()
        return self

    def __exit__(self, *exc):
        self.close()

    def step(self, state, records=(), counts=None, owners=None, entities=(),
             crash_rank=None):
        """Run one logical entity batch and return ``(new_state, report)``.

        ``records`` are Pair-like association records (the logical batch);
        ``counts`` optionally gives the raw-record shard sizes per worker
        (length ``world``, zeros allowed, must sum to ``len(records)``);
        ``owners`` is the input-given entity owner specification (empty/None
        selects deterministic round-robin); ``entities`` declares additional
        possibly isolated entities.
        """
        records = list(records)
        entities = list(entities)
        graph = build_entity_graph(records, entities=entities, owners=owners,
                                    world=self.world)
        counts = _validate_counts(counts, graph.record_count, self.world)
        pieces = shard(records, counts)

        if graph.n_left == 0 and graph.n_right == 0:
            return state, {'loss': 0.0, 'loss_left_to_right': 0.0,
                           'loss_right_to_left': 0.0, 'skipped': True,
                           'worker_pids': [], 'worker_traced_peak_bytes': [],
                           'counts': counts, 'graph_fingerprint': graph.fingerprint()}

        if crash_rank is not None and (not isinstance(crash_rank, int)
                                       or isinstance(crash_rank, bool)
                                       or not 0 <= crash_rank < self.world):
            raise ValueError('crash_rank must be a worker index in [0, world)')

        if not self._workers:
            self._start()
        self._counter += 1
        session = Session(self._connections, self._counter, self.timeout)
        started = time.perf_counter()
        try:
            for rank in range(self.world):
                owned = (graph.owner_left[rank],
                         graph.left_vectors[graph.owner_left[rank]],
                         graph.owner_right[rank],
                         graph.right_vectors[graph.owner_right[rank]])
                session.send(rank, 'start',
                             (rank, pieces[rank], state.params, state.log_scale,
                              rank == crash_rank, owned))

            features = session.receive('features')
            width = state.params['left_w2'].shape[1]
            A = np.zeros((graph.n_left, width), dtype=np.float64)
            B = np.zeros((graph.n_right, width), dtype=np.float64)
            pids = []
            covered_l = np.zeros(graph.n_left, dtype=bool)
            covered_r = np.zeros(graph.n_right, dtype=bool)
            for payload in features:
                rank, li, ar, ri, br, pid = payload
                li = np.asarray(li, dtype=np.int64)
                ri = np.asarray(ri, dtype=np.int64)
                if li.size and (covered_l[li].any() or li.max() >= graph.n_left):
                    raise RuntimeError('duplicate or out-of-range left feature ownership')
                if ri.size and (covered_r[ri].any() or ri.max() >= graph.n_right):
                    raise RuntimeError('duplicate or out-of-range right feature ownership')
                covered_l[li] = True
                covered_r[ri] = True
                A[li] = ar
                B[ri] = br
                pids.append(pid)
            if not covered_l.all() or not covered_r.all():
                raise RuntimeError('entity owners did not publish every canonical entity')
            if not (np.isfinite(A).all() and np.isfinite(B).all()):
                raise RuntimeError('nonfinite published features')

            for rank in range(self.world):
                la = graph.owner_left_anchors[rank]
                ra = graph.owner_right_anchors[rank]
                plan = (la,
                        [tuple(int(i) for i in graph.left_partners[int(a)]) for a in la],
                        ra,
                        [tuple(int(i) for i in graph.right_partners[int(a)]) for a in ra],
                        graph.n_left_anchors, graph.n_right_anchors)
                session.send(rank, 'global', (A, B, plan))

            contribs = session.receive('contribution')
            loss_lr = sum(c[0] for c in contribs)
            loss_rl = sum(c[1] for c in contribs)
            gs_lr = sum(c[4] for c in contribs)
            gs_rl = sum(c[7] for c in contribs)
            ga_lr = np.zeros_like(A)
            gb_lr = np.zeros_like(B)
            ga_rl = np.zeros_like(A)
            gb_rl = np.zeros_like(B)
            for c in contribs:
                ga_lr += c[2]
                gb_lr += c[3]
                ga_rl += c[5]
                gb_rl += c[6]

            ga = 0.5 * (ga_lr + ga_rl)
            gb = 0.5 * (gb_lr + gb_rl)
            scale_gradient = 0.5 * (gs_lr + gs_rl)
            loss = 0.5 * (float(loss_lr) + float(loss_rl))

            for rank in range(self.world):
                session.send(rank, 'owned_gradient',
                             (ga[graph.owner_left[rank]], gb[graph.owner_right[rank]]))

            parameter_pieces = session.receive('parameter_gradient')
            peaks = session.receive('allocation_peak')
            gradients = parameter_sum(parameter_pieces, state.params)
            updated = commit(state, gradients, scale_gradient)

            report = {
                'loss_left_to_right': float(loss_lr),
                'loss_right_to_left': float(loss_rl),
                'loss': float(loss),
                'scale_gradient': float(scale_gradient),
                'scale_gradient_left_to_right': float(gs_lr),
                'scale_gradient_right_to_left': float(gs_rl),
                'gradients': gradients,
                'worker_pids': pids,
                'worker_traced_peak_bytes': [int(p) for p in peaks],
                'wire_bytes_sent': session.bytes_sent,
                'seconds': time.perf_counter() - started,
                'counts': list(counts),
                'entity_counts': {'left': graph.n_left, 'right': graph.n_right},
                'anchor_counts': {'left': graph.n_left_anchors,
                                  'right': graph.n_right_anchors},
                'unique_edges': graph.n_edges,
                'raw_records': graph.record_count,
                'entity_owners': graph.owner_counts(),
                'graph_fingerprint': graph.fingerprint(),
            }
            return updated, report
        except BaseException:
            self.close()
            raise


def reference_entity(state, graph: EntityGraph):
    """Complete-entity-set single-process oracle for the same objective."""
    a, ca = encode(graph.left_vectors, state.params, 'left')
    b, cb = encode(graph.right_vectors, state.params, 'right')
    lr = entity_direction(
        a, b, graph.left_anchors,
        [graph.left_partners[int(i)] for i in graph.left_anchors],
        graph.n_left_anchors, state.log_scale)
    rl = entity_direction(
        b, a, graph.right_anchors,
        [graph.right_partners[int(i)] for i in graph.right_anchors],
        graph.n_right_anchors, state.log_scale)
    loss_lr, anchor_l, key_r, gs_lr = lr
    loss_rl, anchor_r, key_l, gs_rl = rl

    ga = np.zeros_like(a)
    gb = np.zeros_like(b)
    ga[graph.left_anchors] += 0.5 * anchor_l
    ga += 0.5 * key_l
    gb[graph.right_anchors] += 0.5 * anchor_r
    gb += 0.5 * key_r
    scale_gradient = 0.5 * (gs_lr + gs_rl)
    loss = 0.5 * (loss_lr + loss_rl)

    gradients = pullback(ga, ca, state.params, 'left')
    gradients.update(pullback(gb, cb, state.params, 'right'))
    updated = commit(state, gradients, scale_gradient)
    report = {
        'loss_left_to_right': float(loss_lr),
        'loss_right_to_left': float(loss_rl),
        'loss': float(loss),
        'scale_gradient': float(scale_gradient),
        'scale_gradient_left_to_right': float(gs_lr),
        'scale_gradient_right_to_left': float(gs_rl),
        'gradients': gradients,
    }
    return updated, report


# Convenience alias mirroring ``contrastive.engine.Trainer``.
Trainer = EntityTrainer
