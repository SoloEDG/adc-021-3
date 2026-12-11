"""Entity-level many-to-many pairing training acceptance tests (iteration 3).

Covers canonical graph semantics, owner routing/conflicts, the multi-partner
objective gradients, distributed-vs-complete-reference equivalence over
three consecutive updates, atomic rejection/retry, shard/order invariance,
isolated entities, and the fixed seed-121 workload memory envelope.
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contrastive.pairs import Pair
from contrastive.entity import (
    EntityInput, EntityConflict, build_entity_graph, entity_direction,
    normalize_owner_map,
)
from contrastive.state import State
from contrastive.towers import encode
from contrastive.entity_engine import EntityTrainer, reference_entity

FIXTURE_CAP_BYTES = 25_680_464


def make_records(spec, seed=0, left_dim=3, right_dim=2):
    """spec: iterable of (lid, rid) edges; vectors are deterministic per id."""
    rng = np.random.default_rng(seed)
    left_vec = {}
    right_vec = {}
    out = []
    for k, (lid, rid) in enumerate(spec):
        if lid not in left_vec:
            left_vec[lid] = rng.normal(size=left_dim)
        if rid not in right_vec:
            right_vec[rid] = rng.normal(size=right_dim)
        out.append(Pair('e%d' % k, lid, rid, tuple(left_vec[lid]), tuple(right_vec[rid])))
    return out


class GraphSemantics(unittest.TestCase):
    def test_dedup_identity_and_edge(self):
        records = [
            Pair('e0', 'L0', 'R0', (1., 2., 3.), (.1, .2)),
            Pair('e1', 'L0', 'R0', (1., 2., 3.), (.1, .2)),   # same edge resent
            Pair('e2', 'L0', 'R1', (1., 2., 3.), (.3, .4)),
            Pair('e3', 'L1', 'R0', (4., 5., 6.), (.1, .2)),
        ]
        g = build_entity_graph(records, world=3)
        self.assertEqual(g.n_left, 2)
        self.assertEqual(g.n_right, 2)
        self.assertEqual(g.n_edges, 3)
        self.assertEqual(g.edges, (('L0', 'R0'), ('L0', 'R1'), ('L1', 'R0')))
        self.assertEqual(g.left_partners[0], (0, 1))   # L0 -> R0,R1
        self.assertEqual(g.left_partners[1], (0,))     # L1 -> R0
        self.assertEqual(g.right_partners[0], (0, 1))  # R0 -> L0,L1
        self.assertEqual(g.right_partners[1], (0,))    # R1 -> L0
        self.assertEqual(set(g.left_anchors.tolist()), {0, 1})
        self.assertEqual(set(g.right_anchors.tolist()), {0, 1})
        # resending the same positive edge changes neither graph nor fingerprint
        g2 = build_entity_graph(records + [records[0]], world=3)
        self.assertEqual(g2.edges, g.edges)
        self.assertEqual(g2.fingerprint(), g.fingerprint())

    def test_reorder_is_canonical(self):
        spec = [('L0', 'R0'), ('L1', 'R1'), ('L0', 'R1'), ('L2', 'R0'), ('L1', 'R0')]
        records = make_records(spec, seed=1)
        g1 = build_entity_graph(records, world=2)
        rng = np.random.default_rng(9)
        shuffled = records[:]
        rng.shuffle(shuffled)
        g2 = build_entity_graph(shuffled, world=2)
        self.assertEqual(g2.fingerprint(), g1.fingerprint())
        np.testing.assert_array_equal(g2.left_vectors, g1.left_vectors)
        np.testing.assert_array_equal(g2.right_vectors, g1.right_vectors)
        self.assertEqual(g2.left_partners, g1.left_partners)

    def test_vector_conflict_rejects_whole_graph(self):
        bad = [
            Pair('e0', 'L0', 'R0', (1., 2., 3.), (.1, .2)),
            Pair('e1', 'L0', 'R1', (9., 8., 7.), (.3, .4)),
        ]
        with self.assertRaises(EntityConflict):
            build_entity_graph(bad, world=2)
        # conflict against a standalone declaration too
        records = [Pair('e0', 'L0', 'R0', (1., 2., 3.), (.1, .2))]
        with self.assertRaises(EntityConflict):
            build_entity_graph(records, entities=[EntityInput('left', 'L0', (2., 2., 2.))], world=2)

    def test_dimension_and_finiteness_validation(self):
        with self.assertRaises(ValueError):
            build_entity_graph([Pair('e0', 'L0', 'R0', (1., 2.), (.1, .2)),
                                Pair('e1', 'L1', 'R0', (1., 2., 3.), (.1, .2))], world=2)
        with self.assertRaises(ValueError):
            build_entity_graph([Pair('e0', 'L0', 'R0', (1., np.nan, 3.), (.1, .2))], world=2)
        with self.assertRaises(ValueError):
            build_entity_graph([Pair('e0', '', 'R0', (1., 2., 3.), (.1, .2))], world=2)
        with self.assertRaises(ValueError):
            build_entity_graph([Pair('e0', 'L0', '', (1., 2., 3.), (.1, .2))], world=2)

    def test_owner_forms_and_conflicts(self):
        records = make_records([('L0', 'R0'), ('L1', 'R1')], seed=2)
        g = build_entity_graph(records, world=3)
        keys = list(g.owners)
        # tuple keys
        o1 = {('left', 'L0'): 0, ('left', 'L1'): 1,
              ('right', 'R0'): 2, ('right', 'R1'): 0}
        a = normalize_owner_map(o1, 3, known=g.owners)
        # string qualified keys
        o2 = {'left:L0': 0, 'left:L1': 1, 'right:R0': 2, 'right:R1': 0}
        self.assertEqual(normalize_owner_map(o2, 3, known=g.owners), a)
        # nested side maps
        o3 = {'left': {'L0': 0, 'L1': 1}, 'right': {'R0': 2, 'R1': 0}}
        self.assertEqual(normalize_owner_map(o3, 3, known=g.owners), a)
        # bare unique ids resolve
        o4 = {'L0': 0, 'L1': 1, 'R0': 2, 'R1': 0}
        self.assertEqual(normalize_owner_map(o4, 3, known=g.owners), a)
        # rank validation
        with self.assertRaises(ValueError):
            normalize_owner_map({('left', 'L0'): 3}, 3, known=g.owners)
        with self.assertRaises(ValueError):
            normalize_owner_map({('left', 'L0'): True}, 3, known=g.owners)
        # unknown entity
        with self.assertRaises(ValueError):
            normalize_owner_map({('left', 'LX'): 0}, 3, known=g.owners)
        # conflicting declarations merged from a sequence
        with self.assertRaises(EntityConflict):
            normalize_owner_map([{('left', 'L0'): 0}, {('left', 'L0'): 2}], 3, known=g.owners)
        # empty specification -> deterministic complete default
        defaulted = build_entity_graph(records, owners={}, world=3)
        self.assertEqual(set(defaulted.owners), set(g.owners))
        self.assertEqual(sum(defaulted.owner_counts()[r]['left'] for r in range(3)), 2)
        self.assertEqual(sum(defaulted.owner_counts()[r]['right'] for r in range(3)), 2)

    def test_bare_ambiguous_owner_id(self):
        known = {('left', 'X'): 0, ('right', 'X'): 0}
        with self.assertRaises(EntityConflict):
            normalize_owner_map({'X': 0}, 2, known=known)

    def test_isolated_entities_are_candidates_only(self):
        records = [Pair('e0', 'L0', 'R0', (1., 2., 3.), (.1, .2))]
        g = build_entity_graph(
            records,
            entities=[EntityInput('left', 'Liso', (7., 7., 7.)),
                      ('right', 'Riso', (9., 9.))],
            world=2)
        self.assertEqual(g.n_left, 2)
        self.assertEqual(g.n_right, 2)
        self.assertEqual(g.n_edges, 1)
        self.assertEqual(g.left_anchors.tolist(), [0])       # L0 only
        self.assertEqual(g.right_anchors.tolist(), [0])     # R0 only
        self.assertIn(('left', 'Liso'), g.owners)
        self.assertIn(('right', 'Riso'), g.owners)
        np.testing.assert_array_equal(g.left_vectors[1], (7., 7., 7.))
        np.testing.assert_array_equal(g.right_vectors[1], (9., 9.))


class ObjectiveMath(unittest.TestCase):
    def test_finite_difference_multi_partner(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(4, 3))
        b = rng.normal(size=(6, 3))
        anchors = np.array([0, 1, 2, 3])
        partners = [(0, 2), (1, 3, 5), (4,), (0, 1, 2, 3, 4, 5)]
        t = 0.35
        loss, ag, cg, gs = entity_direction(a, b, anchors, partners, 4, t)

        def value(aa, bb, tt):
            return entity_direction(aa, bb, anchors, partners, 4, tt)[0]

        for arr, grad in ((a, ag), (b, cg)):
            for ix in np.ndindex(arr.shape):
                old = arr[ix]
                arr[ix] = old + 1e-6
                lp = value(a, b, t)
                arr[ix] = old - 1e-6
                lm = value(a, b, t)
                arr[ix] = old
                self.assertAlmostEqual(grad[ix], (lp - lm) / 2e-6, places=6)
        lp = value(a, b, t + 1e-6)
        lm = value(a, b, t - 1e-6)
        self.assertAlmostEqual(gs, (lp - lm) / 2e-6, places=6)
        self.assertTrue(np.isfinite(loss) and loss > 0)

    def test_split_anchor_calls_reconstruct_full(self):
        rng = np.random.default_rng(11)
        a = rng.normal(size=(5, 4))
        b = rng.normal(size=(7, 4))
        partners = [(0, 1), (2, 3, 4), (5,), (0, 6), (1, 2, 3)]
        full = entity_direction(a, b, np.arange(5), partners, 5, 0.1)
        p1 = partners[:2]
        p2 = partners[2:]
        s1 = entity_direction(a, b, [0, 1], p1, 5, 0.1)
        s2 = entity_direction(a, b, [2, 3, 4], p2, 5, 0.1)
        self.assertAlmostEqual(s1[0] + s2[0], full[0], places=13)
        np.testing.assert_allclose(s1[3] + s2[3], full[3], atol=1e-14)
        ga = np.zeros_like(a)
        ga[[0, 1]] = s1[1]
        ga[[2, 3, 4]] = s2[1]
        np.testing.assert_allclose(ga, full[1], atol=1e-14)
        np.testing.assert_allclose(s1[2] + s2[2], full[2], atol=1e-14)

    def test_empty_anchor_call_is_zero(self):
        a = np.zeros((2, 3))
        b = np.zeros((3, 3))
        loss, ag, cg, gs = entity_direction(a, b, [], [], 1, 0.0)
        self.assertEqual((loss, gs), (0.0, 0.0))
        self.assertEqual(ag.shape, (0, 3))
        np.testing.assert_array_equal(cg, np.zeros((3, 3)))


class DistributedEntityTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = make_records(
            [('L0', 'R0'), ('L0', 'R1'), ('L1', 'R0'), ('L1', 'R2'),
             ('L2', 'R1'), ('L2', 'R2'), ('L3', 'R0'), ('L3', 'R3'),
             ('L4', 'R3'), ('L4', 'R4')], seed=21, left_dim=3, right_dim=2)
        cls.graph = build_entity_graph(cls.records, world=3)
        cls.owners_balanced = {}
        for i, eid in enumerate(cls.graph.left_ids):
            cls.owners_balanced[('left', eid)] = i % 3
        for i, eid in enumerate(cls.graph.right_ids):
            cls.owners_balanced[('right', eid)] = i % 3

    def _assert_matches_reference(self, state, got, report, ref_state, ref_report, places=11):
        self.assertAlmostEqual(report['loss_left_to_right'], ref_report['loss_left_to_right'], places=12)
        self.assertAlmostEqual(report['loss_right_to_left'], ref_report['loss_right_to_left'], places=12)
        self.assertAlmostEqual(report['loss'], ref_report['loss'], places=12)
        self.assertAlmostEqual(report['scale_gradient'], ref_report['scale_gradient'], places=12)
        for k in state.params:
            np.testing.assert_allclose(got.params[k], ref_state.params[k], atol=10 ** -places, rtol=0)
            np.testing.assert_allclose(got.m[k], ref_state.m[k], atol=10 ** -places, rtol=0)
            np.testing.assert_allclose(got.v[k], ref_state.v[k], atol=10 ** -places, rtol=0)
            np.testing.assert_allclose(report['gradients'][k], ref_report['gradients'][k],
                                       atol=10 ** -places, rtol=0)
        self.assertAlmostEqual(got.log_scale, ref_state.log_scale, places=places)
        self.assertAlmostEqual(got.scale_m, ref_state.scale_m, places=places)
        self.assertAlmostEqual(got.scale_v, ref_state.scale_v, places=places)
        self.assertEqual(got.step, ref_state.step)

    def test_three_steps_various_shards_and_owners(self):
        state = State.fresh(3, 2, 5, 4, seed=21)
        ref = State.fresh(3, 2, 5, 4, seed=21)
        self.assertEqual(state.fingerprint(), ref.fingerprint())
        with EntityTrainer(world=3, timeout=60) as tr:
            plans = [
                ([3, 3, 4], self.owners_balanced),
                ([0, 10, 0], {}),
                ([4, 3, 3], {k: 0 for k in self.graph.owners}),
            ]
            for step_i, (counts, owners) in enumerate(plans, start=1):
                ref, rr = reference_entity(ref, self.graph)
                state, report = tr.step(state, self.records, counts=counts, owners=owners)
                self._assert_matches_reference(state, state, report, ref, rr)
                self.assertEqual(state.step, step_i)
                self.assertEqual(len(set(report['worker_pids'])), 3)
                self.assertNotIn(os.getpid(), report['worker_pids'])
                self.assertTrue(all(p > 0 for p in report['worker_traced_peak_bytes']))
                self.assertEqual(report['entity_counts'], {'left': 5, 'right': 5})
                self.assertEqual(report['anchor_counts'], {'left': 5, 'right': 5})
                self.assertEqual(report['unique_edges'], 10)

    def test_conflict_rejects_without_polluting_state_and_retry(self):
        state = State.fresh(3, 2, 5, 4, seed=5)
        before = state.fingerprint()
        bad_vector = self.records + [Pair('bad', 'L0', 'R0', (99., 99., 99.),
                                          tuple(self.records[0].right))]
        owners_w2 = {}
        for i, eid in enumerate(self.graph.left_ids):
            owners_w2[('left', eid)] = i % 2
        for i, eid in enumerate(self.graph.right_ids):
            owners_w2[('right', eid)] = i % 2
        with EntityTrainer(world=2, timeout=60) as tr:
            with self.assertRaises(EntityConflict):
                tr.step(state, bad_vector, counts=[len(bad_vector) // 2,
                                                    len(bad_vector) - len(bad_vector) // 2])
            self.assertEqual(state.fingerprint(), before)
            with self.assertRaises(EntityConflict):
                tr.step(state, self.records, counts=[5, 5],
                        owners=[{('left', 'L0'): 0}, {('left', 'L0'): 1}])
            self.assertEqual(state.fingerprint(), before)
            # corrected input retries on the same long-lived worker group
            got, report = tr.step(state, self.records, counts=[5, 5],
                                  owners=owners_w2)
            self.assertEqual(got.step, 1)
            self.assertNotEqual(got.fingerprint(), before)
            ref, rr = reference_entity(State.fresh(3, 2, 5, 4, seed=5), self.graph)
            np.testing.assert_allclose(got.params['left_w1'], ref.params['left_w1'], atol=1e-11)

    def test_worker_crash_recycles_and_retries(self):
        state = State.fresh(3, 2, 5, 4, seed=6)
        before = state.fingerprint()
        with EntityTrainer(world=2, timeout=30) as tr:
            with self.assertRaises(RuntimeError):
                tr.step(state, self.records[:6], counts=[3, 3], crash_rank=1)
            self.assertEqual(state.fingerprint(), before)
            got, report = tr.step(state, self.records[:6], counts=[3, 3])
            self.assertEqual(got.step, 1)
            self.assertEqual(len(set(report['worker_pids'])), 2)

    def test_reorder_and_redelivery_do_not_change_update(self):
        rng = np.random.default_rng(3)
        shuffled = self.records[:]
        rng.shuffle(shuffled)
        redelivered = shuffled + [self.records[0], self.records[5]]
        s_a = State.fresh(3, 2, 5, 4, seed=8)
        s_b = State.fresh(3, 2, 5, 4, seed=8)
        owners = self.owners_balanced
        with EntityTrainer(world=3, timeout=60) as tr:
            a, ra = tr.step(s_a, self.records, counts=[4, 3, 3], owners=owners)
            counts_b = [len(redelivered) // 3] * 3
            counts_b[2] = len(redelivered) - sum(counts_b[:2])
            b, rb = tr.step(s_b, redelivered, counts=counts_b, owners=owners)
        self.assertAlmostEqual(ra['loss'], rb['loss'], places=13)
        for k in s_a.params:
            np.testing.assert_allclose(a.params[k], b.params[k], atol=1e-14, rtol=0)
            np.testing.assert_allclose(a.m[k], b.m[k], atol=1e-14, rtol=0)
            np.testing.assert_allclose(a.v[k], b.v[k], atol=1e-14, rtol=0)

    def test_isolated_entities_included_in_global_candidates(self):
        records = [Pair('e0', 'L0', 'R0', (1., 0., 0.), (1., 0.))]
        extra = [EntityInput('left', 'Lalone', (0., 1., 0.)),
                 EntityInput('right', 'Ralone', (0., 1.))]
        g = build_entity_graph(records, entities=extra, world=2)
        state = State.fresh(3, 2, 4, 3, seed=13)
        ref, rr = reference_entity(state, g)
        with EntityTrainer(world=2, timeout=60) as tr:
            got, rep = tr.step(state, records, counts=[1, 0], owners={}, entities=extra)
        self._assert_matches_reference(state, got, rep, ref, rr)
        # The isolated right entity really enlarges the candidate softmax:
        # removing it changes the directional loss.
        a, _ = encode(g.left_vectors, state.params, 'left')
        b_full, _ = encode(g.right_vectors, state.params, 'right')
        b_no_iso = b_full[:1]
        full = entity_direction(a, b_full, g.left_anchors,
                                [g.left_partners[0]], 1, state.log_scale)[0]
        shrunk = entity_direction(a[:1], b_no_iso, [0], [(0,)], 1, state.log_scale)[0]
        self.assertNotAlmostEqual(full, shrunk, places=6)

    def test_empty_batch_is_no_step(self):
        state = State.fresh(3, 2, 5, 4, seed=9)
        before = state.fingerprint()
        with EntityTrainer(world=2) as tr:
            got, report = tr.step(state, [], [0, 0])
        self.assertEqual(got.fingerprint(), before)
        self.assertTrue(report['skipped'])
        self.assertEqual(report['loss'], 0.0)


class FixedWorkloadAcceptance(unittest.TestCase):
    """Seed-121 fixture: 512 images / 768 texts / 1536 records, model seed 21."""

    def test_three_steps_and_memory_envelope(self):
        from benchmarks.fixtures import entity_graph
        records = entity_graph()
        self.assertEqual(len(records), 1536)
        g = build_entity_graph(records, world=3)
        self.assertEqual((g.n_left, g.n_right), (512, 768))
        self.assertEqual(g.record_count, 1536)
        self.assertEqual(g.n_edges, 1534)  # two cross-block duplicate positive edges
        owners = {}
        for i, eid in enumerate(g.left_ids):
            owners[('left', eid)] = i % 3
        for i, eid in enumerate(g.right_ids):
            owners[('right', eid)] = i % 3
        state = State.fresh(8, 6, 32, 16, seed=21)
        ref = State.fresh(8, 6, 32, 16, seed=21)
        with EntityTrainer(world=3, timeout=120) as tr:
            warm = State.fresh(8, 6, 32, 16, seed=21)
            tr.step(warm, records, counts=[512, 512, 512], owners=owners)  # one warmup
            for step_i in range(1, 4):
                ref, rr = reference_entity(ref, g)
                state, report = tr.step(state, records, counts=[512, 512, 512], owners=owners)
                max_param = max(float(np.max(np.abs(state.params[k] - ref.params[k])))
                                for k in state.params)
                max_m = max(float(np.max(np.abs(state.m[k] - ref.m[k]))) for k in state.params)
                max_v = max(float(np.max(np.abs(state.v[k] - ref.v[k]))) for k in state.params)
                self.assertLessEqual(max(max_param, max_m, max_v), 1e-11)
                self.assertAlmostEqual(report['loss'], rr['loss'], places=11)
                for peak in report['worker_traced_peak_bytes']:
                    self.assertLessEqual(peak, FIXTURE_CAP_BYTES,
                                         msg='worker peak %d exceeds cap %d' % (peak, FIXTURE_CAP_BYTES))
                self.assertEqual(len(set(report['worker_pids'])), 3)
                self.assertEqual(state.step, step_i)
                if step_i == 3:
                    self.assertAlmostEqual(state.log_scale, ref.log_scale, places=11)
                    self.assertAlmostEqual(state.scale_m, ref.scale_m, places=11)
                    self.assertAlmostEqual(state.scale_v, ref.scale_v, places=11)


if __name__ == '__main__':
    unittest.main()
