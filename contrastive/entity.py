"""Entity-level many-to-many paired contrastive training (iteration 3).

The occurrence-level baseline in :mod:`contrastive.engine` expands every
record into a separate observation.  This module instead treats the real
entities and their known associations as the learning unit:

* the same ``(side, identity)`` is one input entity however many records
  mention it;
* the same positive association ``(left_id, right_id)`` inside one logical
  batch is counted exactly once;
* for one anchor every unique known partner contributes its own negative
  log-probability of the correct partner under a softmax over **all** unique
  opposite-side entities of the logical batch (isolated entities are valid
  candidates but never anchors);
* each direction is averaged by its own number of unique anchors and the two
  directional targets are combined with equal weight.

All arrays are float64 and the numerical model (tower, smooth norm, Adam
state) is the public baseline model from :mod:`contrastive.towers` /
:mod:`contrastive.state`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

LEFT = 'left'
RIGHT = 'right'
SIDES = (LEFT, RIGHT)


class EntityConflict(ValueError):
    """A canonical entity declares incompatible vectors or owners.

    The whole step must be rejected before any worker state is touched; the
    caller may correct the input and retry with the previous State.
    """


def key_of(side: str, eid: str) -> tuple:
    if side not in SIDES:
        raise ValueError('side must be %r or %r' % (LEFT, RIGHT))
    if not isinstance(eid, str) or not eid:
        raise ValueError('entity identity must be a nonempty string')
    return (side, eid)


def _vector(value: Any, side: str, eid: str, expected_dim: int | None = None) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError('entity %r/%r vector must be numeric' % (side, eid)) from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError('entity %r/%r vector must be a nonempty 1-D vector' % (side, eid))
    if not np.isfinite(arr).all():
        raise ValueError('entity %r/%r vector must be finite' % (side, eid))
    if expected_dim is not None and arr.shape[0] != expected_dim:
        raise ValueError(
            'incompatible %s feature dimension for %r: %d != %d'
            % (side, eid, arr.shape[0], expected_dim))
    return arr


@dataclass(frozen=True)
class EntityInput:
    """A standalone entity declaration that may have no association edge."""
    side: str
    eid: str
    vector: Any


def _coerce_entity(decl: Any) -> tuple[str, str, Any]:
    if isinstance(decl, EntityInput):
        return decl.side, decl.eid, decl.vector
    if isinstance(decl, Mapping):
        side = decl.get('side')
        eid = decl.get('id', decl.get('eid', decl.get('identity')))
        vector = decl.get('vector', decl.get('x', decl.get('values')))
        if side is None or eid is None or vector is None:
            raise ValueError('entity mapping needs side/id/vector')
        return side, eid, vector
    if isinstance(decl, (tuple, list)) and len(decl) == 3:
        return decl[0], decl[1], decl[2]
    raise ValueError('unsupported standalone entity declaration: %r' % (decl,))


def _parse_owner_key(raw: Any) -> tuple[str, str] | None:
    """Parse one owner-map key; return None when it is not entity-qualified."""
    if isinstance(raw, tuple) and len(raw) == 2 and raw[0] in SIDES:
        return raw[0], raw[1]
    if isinstance(raw, str) and ':' in raw:
        prefix, eid = raw.split(':', 1)
        prefix = {'l': LEFT, 'L': LEFT, 'left': LEFT,
                  'r': RIGHT, 'R': RIGHT, 'right': RIGHT}.get(prefix)
        if prefix is not None and eid:
            return prefix, eid
    return None


def normalize_owner_map(owners: Any, world: int,
                        known: Mapping[tuple, int] | None = None) -> dict[tuple, int]:
    """Normalize an owner specification into ``{(side, eid): rank}``.

    Accepted forms:

    * ``None`` / ``{}`` -> empty mapping (caller fills the deterministic
      round-robin default);
    * ``{(side, eid): rank}`` with tuple or ``'left:id'`` string keys;
    * ``{'left': {id: rank}, 'right': {id: rank}}`` nested form;
    * a bare id when that id is unique across both sides;
    * a sequence of such mappings, merged as declarations; conflicting
      ranks for the same entity raise :class:`EntityConflict`.
    """
    if not isinstance(world, int) or isinstance(world, bool) or world < 1:
        raise ValueError('world must be a positive integer')

    def check_rank(rank: Any, where: str) -> int:
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise ValueError('owner rank must be an integer process index, got %r' % (rank,))
        if not 0 <= rank < world:
            raise ValueError('owner rank %d outside [0, %d)' % (rank, world))
        return rank

    merged: dict[tuple, int] = {}

    def absorb(mapping: Mapping, declaration_index: int | None = None) -> None:
        if not isinstance(mapping, Mapping):
            raise ValueError('owner specification must be a mapping or a sequence of mappings')
        nested = all(isinstance(v, Mapping) for v in mapping.values()) and len(mapping) > 0
        # Empty mapping is ambiguous; treat as a flat (empty) declaration.
        if nested and not any(_parse_owner_key(k) is not None for k in mapping):
            for side in SIDES:
                table = mapping.get(side)
                if table is None:
                    continue
                if not isinstance(table, Mapping):
                    raise ValueError('nested owners[%r] must be a mapping' % side)
                for eid, rank in table.items():
                    k = key_of(side, eid)
                    rank = check_rank(rank, k)
                    _assign(merged, k, rank, declaration_index)
            return
        for raw_key, rank in mapping.items():
            parsed = _parse_owner_key(raw_key)
            if parsed is None:
                if isinstance(raw_key, str):
                    # Bare identity: resolve only when unambiguous.
                    candidates = [key_of(side, raw_key) for side in SIDES]
                    if known is not None:
                        hits = [k for k in candidates if k in known]
                        if len(hits) == 1:
                            parsed = hits[0]
                        elif len(hits) > 1:
                            raise EntityConflict(
                                'bare owner id %r is ambiguous on both sides' % raw_key)
                        else:
                            raise ValueError('owner references unknown entity %r' % raw_key)
                    else:
                        # Without the entity catalogue the caller must qualify.
                        raise ValueError(
                            'owner key %r must be (side, id) or "side:id"' % (raw_key,))
                else:
                    raise ValueError('unsupported owner key %r' % (raw_key,))
            k = key_of(parsed[0], parsed[1])
            _assign(merged, k, check_rank(rank, k), declaration_index)

    def _assign(store: dict, k: tuple, rank: int, decl_index: int | None) -> None:
        old = store.get(k)
        if old is not None and old != rank:
            where = ' declaration %d' % decl_index if decl_index is not None else ''
            raise EntityConflict(
                'entity %r assigned to owners rank %d and %d%s' % (k, old, rank, where))
        store[k] = rank

    if owners is None:
        return merged
    if isinstance(owners, Mapping):
        absorb(owners)
    elif isinstance(owners, Sequence) and not isinstance(owners, (str, bytes)):
        for idx, item in enumerate(owners):
            absorb(item, idx)
    else:
        raise ValueError('owners must be a mapping, a sequence of mappings, or None')
    if known is not None:
        unknown = sorted(set(merged) - set(known))
        if unknown:
            raise ValueError('owners reference entities not present in the batch: %r' % unknown[:5])
    return merged


def default_owners(left_ids: Sequence[str], right_ids: Sequence[str], world: int) -> dict[tuple, int]:
    """Deterministic balanced round-robin ownership over canonical order."""
    out: dict[tuple, int] = {}
    for i, eid in enumerate(left_ids):
        out[(LEFT, eid)] = i % world
    offset = len(left_ids)
    for i, eid in enumerate(right_ids):
        out[(RIGHT, eid)] = (offset + i) % world
    return out


@dataclass
class EntityGraph:
    """Canonical, order-independent entity graph of one logical batch."""
    left_ids: tuple[str, ...]
    right_ids: tuple[str, ...]
    left_vectors: np.ndarray
    right_vectors: np.ndarray
    edges: tuple[tuple[str, str], ...]
    left_partners: tuple[tuple[int, ...], ...]
    right_partners: tuple[tuple[int, ...], ...]
    left_anchors: np.ndarray
    right_anchors: np.ndarray
    owners: dict[tuple, int]
    owner_left: dict[int, np.ndarray]
    owner_right: dict[int, np.ndarray]
    owner_left_anchors: dict[int, np.ndarray]
    owner_right_anchors: dict[int, np.ndarray]
    record_count: int
    declaration_count: int = 0

    @property
    def n_left(self) -> int:
        return len(self.left_ids)

    @property
    def n_right(self) -> int:
        return len(self.right_ids)

    @property
    def n_left_anchors(self) -> int:
        return int(self.left_anchors.shape[0])

    @property
    def n_right_anchors(self) -> int:
        return int(self.right_anchors.shape[0])

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def owner_counts(self) -> dict[int, dict[str, int]]:
        return {r: {'left': int(self.owner_left[r].shape[0]),
                    'right': int(self.owner_right[r].shape[0])}
                for r in sorted(self.owner_left)}

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({
            'left_ids': list(self.left_ids),
            'right_ids': list(self.right_ids),
            'edges': [list(e) for e in self.edges],
            'owners': ['%s|%s=%d' % (s, e, r) for (s, e), r in sorted(self.owners.items())],
            'left_vector_sha': hashlib.sha256(self.left_vectors.tobytes()).hexdigest(),
            'right_vector_sha': hashlib.sha256(self.right_vectors.tobytes()).hexdigest(),
        }, sort_keys=True, allow_nan=False).encode())
        return h.hexdigest()


def build_entity_graph(records: Iterable[Any] = (),
                       entities: Iterable[Any] = (),
                       owners: Any = None,
                       world: int = 1) -> EntityGraph:
    """Canonicalize records + standalone entities into an :class:`EntityGraph`.

    ``records`` are Pair-like association records (attributes
    ``left_id/right_id/left/right``); duplicate records and duplicate edges
    are collapsed.  ``entities`` optionally declares isolated/candidate-only
    entities as :class:`EntityInput`, ``(side, id, vector)`` triples or
    mappings.  Vector or owner conflicts raise :class:`EntityConflict`.
    """
    if not isinstance(world, int) or isinstance(world, bool) or world < 1:
        raise ValueError('world must be a positive integer')

    vectors: dict[str, dict[str, np.ndarray]] = {LEFT: {}, RIGHT: {}}
    dims: dict[str, int | None] = {LEFT: None, RIGHT: None}
    edge_set: set[tuple[str, str]] = set()
    record_count = 0
    declaration_count = 0

    def register(side: str, eid: str, vector: Any) -> None:
        k = key_of(side, eid)
        arr = _vector(vector, side, eid, dims[side])
        if dims[side] is None:
            dims[side] = arr.shape[0]
        old = vectors[side].get(eid)
        if old is not None and not np.array_equal(old, arr):
            raise EntityConflict(
                'entity %r has conflicting vectors across records/declarations' % (k,))
        vectors[side][eid] = arr

    for rec in records:
        record_count += 1
        lid = getattr(rec, 'left_id', None)
        rid = getattr(rec, 'right_id', None)
        lv = getattr(rec, 'left', None)
        rv = getattr(rec, 'right', None)
        if not all(isinstance(x, str) and x for x in (lid, rid)):
            raise ValueError('association records require nonempty string left_id/right_id')
        if lv is None or rv is None:
            raise ValueError('association records require left/right vectors')
        register(LEFT, lid, lv)
        register(RIGHT, rid, rv)
        edge_set.add((lid, rid))

    for decl in entities:
        declaration_count += 1
        side, eid, vector = _coerce_entity(decl)
        register(side, eid, vector)

    left_ids = tuple(sorted(vectors[LEFT]))
    right_ids = tuple(sorted(vectors[RIGHT]))
    li = {eid: i for i, eid in enumerate(left_ids)}
    ri = {eid: i for i, eid in enumerate(right_ids)}
    left_vectors = np.stack([vectors[LEFT][e] for e in left_ids]) if left_ids else np.zeros((0, 0))
    right_vectors = np.stack([vectors[RIGHT][e] for e in right_ids]) if right_ids else np.zeros((0, 0))
    if dims[LEFT] is not None:
        left_vectors = left_vectors.reshape((len(left_ids), dims[LEFT])) if left_ids else np.zeros((0, dims[LEFT]))
    if dims[RIGHT] is not None:
        right_vectors = right_vectors.reshape((len(right_ids), dims[RIGHT])) if right_ids else np.zeros((0, dims[RIGHT]))

    edges = tuple(sorted(edge_set))
    left_partner_sets: dict[int, set[int]] = {i: set() for i in range(len(left_ids))}
    right_partner_sets: dict[int, set[int]] = {i: set() for i in range(len(right_ids))}
    for lid, rid in edges:
        left_partner_sets[li[lid]].add(ri[rid])
        right_partner_sets[ri[rid]].add(li[lid])
    left_partners = tuple(tuple(sorted(s)) for s in left_partner_sets.values())
    right_partners = tuple(tuple(sorted(s)) for s in right_partner_sets.values())
    left_anchors = np.asarray([i for i, p in enumerate(left_partners) if p], dtype=np.int64)
    right_anchors = np.asarray([i for i, p in enumerate(right_partners) if p], dtype=np.int64)

    known = {(LEFT, e): 0 for e in left_ids}
    known.update({(RIGHT, e): 0 for e in right_ids})
    assigned = normalize_owner_map(owners, world, known=known)
    if not assigned:
        assigned = default_owners(left_ids, right_ids, world)
    else:
        defaulted = default_owners(left_ids, right_ids, world)
        for k, rank in defaulted.items():
            assigned.setdefault(k, rank)

    owner_left = {r: np.asarray([i for i, e in enumerate(left_ids) if assigned[(LEFT, e)] == r],
                                dtype=np.int64) for r in range(world)}
    owner_right = {r: np.asarray([i for i, e in enumerate(right_ids) if assigned[(RIGHT, e)] == r],
                                 dtype=np.int64) for r in range(world)}
    owner_left_anchors = {
        r: np.asarray([i for i in left_anchors if assigned[(LEFT, left_ids[int(i)])] == r],
                      dtype=np.int64) for r in range(world)}
    owner_right_anchors = {
        r: np.asarray([i for i in right_anchors if assigned[(RIGHT, right_ids[int(i)])] == r],
                      dtype=np.int64) for r in range(world)}

    return EntityGraph(
        left_ids=left_ids, right_ids=right_ids,
        left_vectors=left_vectors, right_vectors=right_vectors,
        edges=edges, left_partners=left_partners, right_partners=right_partners,
        left_anchors=left_anchors, right_anchors=right_anchors,
        owners=assigned, owner_left=owner_left, owner_right=owner_right,
        owner_left_anchors=owner_left_anchors, owner_right_anchors=owner_right_anchors,
        record_count=record_count, declaration_count=declaration_count)


def _partner_index_arrays(partners: Sequence[Sequence[int]], m: int, candidate_count: int):
    if len(partners) != m:
        raise ValueError('one partner sequence per anchor required')
    sizes = np.empty(m, dtype=np.int64)
    pieces = []
    for i, p in enumerate(partners):
        arr = np.asarray(p, dtype=np.int64)
        if arr.size == 0:
            raise ValueError('anchor %d has no known partner; it is not an anchor' % i)
        if np.any(arr < 0) or np.any(arr >= candidate_count) or len(np.unique(arr)) != arr.size:
            raise ValueError('partner indices out of range or duplicated for anchor %d' % i)
        sizes[i] = arr.size
        pieces.append(arr)
    rows = np.repeat(np.arange(m, dtype=np.int64), sizes)
    cols = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int64)
    edge_degree = np.repeat(sizes, sizes)
    return rows, cols, sizes, edge_degree


def entity_direction(anchor_feat: np.ndarray,
                     candidate_feat: np.ndarray,
                     anchor_idx: Sequence[int],
                     partners: Sequence[Sequence[int]],
                     global_anchor_count: int,
                     log_scale: float):
    """One directional entity many-to-many objective and its feature gradients.

    The softmax candidate set is the full ``candidate_feat`` matrix (every
    unique opposite-side entity of the logical batch).  ``anchor_idx`` selects
    the anchors computed by the caller; ``global_anchor_count`` is the number
    of unique anchors for this direction in the whole batch, so each
    distributed caller normalizes with the same global denominator.

    Returns ``(loss_share, anchor_grad, candidate_grad, scale_grad)`` where
    ``loss_share`` is already divided by ``global_anchor_count`` and the
    gradients are derivatives of that normalized directional objective
    (the equal-weight 1/2 synthesis is applied by the caller).
    """
    anchor_feat = np.asarray(anchor_feat, dtype=np.float64)
    candidate_feat = np.asarray(candidate_feat, dtype=np.float64)
    idx = np.asarray(anchor_idx, dtype=np.int64)
    if not np.isfinite(log_scale) or not -12 <= log_scale <= 12:
        raise ValueError('log scale outside supported range')
    if anchor_feat.ndim != 2 or candidate_feat.ndim != 2:
        raise ValueError('feature matrices must be 2-D')
    d = anchor_feat.shape[1]
    if candidate_feat.shape[1] != d:
        raise ValueError('anchor/candidate embedding widths differ')
    if idx.size == 0:
        z = np.zeros((0, d), dtype=np.float64)
        return 0.0, z, np.zeros_like(candidate_feat), 0.0
    if len(np.unique(idx)) != idx.size or np.any(idx < 0) or np.any(idx >= anchor_feat.shape[0]):
        raise ValueError('invalid local anchor indices')
    if not np.isfinite(anchor_feat).all() or not np.isfinite(candidate_feat).all():
        raise ValueError('nonfinite features')
    if not isinstance(global_anchor_count, (int, np.integer)) or global_anchor_count < idx.size:
        raise ValueError('global anchor count must cover the local anchors and be positive')
    global_a = int(global_anchor_count)

    m = idx.size
    c_count = candidate_feat.shape[0]
    rows, cols, sizes, edge_degree = _partner_index_arrays(partners, m, c_count)

    scale = float(np.exp(log_scale))
    ai = anchor_feat[idx]
    scores = (ai @ candidate_feat.T) * scale          # m x C, original logits

    peak = scores.max(axis=1, keepdims=True)
    shifted = scores - peak
    exp = np.exp(shifted)
    del shifted
    zsum = exp.sum(axis=1, keepdims=True)
    log_norm = peak[:, 0] + np.log(zsum[:, 0])       # log sum exp of original logits
    prob = exp / zsum
    del exp, zsum

    # Mean of per-partner correct-partner NLL, inner average over the anchor's
    # unique partners, outer average over ALL global unique anchors.
    partner_logits = scores[rows, cols]
    nll_edges = log_norm[rows] - partner_logits
    edge_weight = 1.0 / (global_a * edge_degree.astype(np.float64))
    loss_share = float(np.sum(nll_edges * edge_weight))

    # dL/d scores = (softmax - uniform-over-partners target) / global_a
    ds = prob * (1.0 / global_a)
    ds[rows, cols] -= edge_weight
    scale_grad = float(np.sum(ds * scores))

    anchor_grad = ds @ candidate_feat * scale         # m x d, at local anchor rows
    candidate_grad = ds.T @ ai * scale                # C x d, all candidate rows
    if not (np.isfinite(anchor_grad).all() and np.isfinite(candidate_grad).all()):
        raise ValueError('nonfinite entity objective gradient')
    return loss_share, anchor_grad, candidate_grad, scale_grad


# Descriptive aliases matching the baseline ``objective.anchor_loss`` naming.
entity_loss = entity_direction

# The canonical graph is the entity-level registry of accepted identities/edges.
EntityRegistry = EntityGraph
