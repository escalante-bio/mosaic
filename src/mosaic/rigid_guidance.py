"""Rigid-body epitope guidance for AF3-style diffusion samplers.

This follows the early pass of OpenDDE's training-free epitope guidance. At chosen noise
levels, the denoiser's clean estimate x0 is checked against an epitope request: at least K
of the epitope residues must have a heavy atom within `gate` Å of a paratope atom. If the
request is not met, the moving group (the binder) is moved as one rigid body, by local
refinement, a search over candidate poses and a second refinement, and the sampler takes its
next step from the corrected estimate. The target never moves, the binder keeps its internal
geometry, and a sample that already meets the request is returned unchanged.

The energy of a binder pose is

    E = 0.5 * sum over the K epitope residues closest to the paratope of relu(d - 4.5)^2
        + 10 * sum over binder-target atom pairs of relu(0.85 (r_a + r_b) - d)^2

with RDKit van der Waals radii. A pair closer than 0.75 (r_a + r_b) is a severe overlap:
search drops poses with one, and refinement never creates one. The search adds
`displacement * rmsd^2` to each candidate's energy, where rmsd (Å) is the binder's move
from the pose it started from, so a positive weight prefers the nearest acceptable pose
over a distant one with a slightly lower energy. It also adds `miss_weight` times the
number of epitope residues a pose still needs within `gate` Å to meet the request; a
weight larger than any difference in the other terms ranks every pose that meets the
request above every pose that does not.

`guide_sampler` wraps a jfold `StructureSampler`'s denoiser with `GuidedDenoise`, so the
guidance needs no change to the sampler:

    guide = epitope_guide(model.atoms(features), moving_tokens=..., paratope_tokens=...,
                          epitope_tokens=..., min_fraction=0.5)
    sampler = guide_sampler(
        model.structure_sampler(trunk, model.upstream_sampler()),
        guide,
        max_level=200.0,
    )

The binder-target clash terms are computed either densely or from a cell list of the target
atoms (`clash="cell"`, the default), which gives the same values to float32 rounding.

Models that rebuild the binder's atoms from the sequence during design (ESMFold2, OpenDDE,
Mol-1, ProMERA and Protenix design features) move the target's atoms with it, so a guide for
them can be built inside `jit` with `EpitopeGuide.from_atoms(model.atoms(features), ...)`."""

import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int
from jfold.sampling.core import Denoise, SamplerSettings
from jfold.sampling.structure import StructureSampler

from mosaic.structure_prediction import AtomInfo

SOFT = 0.85  # pairs closer than SOFT * (r_a + r_b) overlap
HARD = 0.75  # pairs closer than HARD * (r_a + r_b) overlap severely
CLASH_WEIGHT = 10.0
TARGET = 4.5  # Å, the contact energy pulls epitope residues to within this distance

# RDKit van der Waals radii (Å) by atomic number; other elements get `DEFAULT_RADIUS`.
VDW_RADII = {
    1: 1.2,
    6: 1.7,
    7: 1.6,
    8: 1.55,
    9: 1.5,
    15: 1.95,
    16: 1.8,
    17: 1.8,
    34: 1.9,
}
DEFAULT_RADIUS = 1.8
_RADII = np.full(128, DEFAULT_RADIUS, np.float32)  # by atomic number
for _z, _r in VDW_RADII.items():
    _RADII[_z] = _r

# Candidate poses of the search: approach axes x spins about the axis x stand-offs.
NORMAL_RADIUS = (
    12.0  # Å, target atoms within this of the epitope centre give its normal
)
TILT_DEGREES = 15.0
TILTS = 12
FIBONACCI_AXES = 24
SPINS = 24
STANDOFFS = (2.0, 4.0, 6.0, 9.0, 12.0)
TIP_FRACTION = 0.1  # the tip is the mean of the paratope atoms furthest along its face
# Local poses: small rotations about the binder's centre, combined with small shifts.
LOCAL_AXES = 12
LOCAL_DEGREES = (10.0, 20.0, 30.0)
LOCAL_DIRECTIONS = 14  # the six faces and eight corners of a cube
LOCAL_SHIFTS = (2.0, 4.0)  # Å
NUM_LOCAL = (1 + LOCAL_AXES * len(LOCAL_DEGREES)) * (
    1 + LOCAL_DIRECTIONS * len(LOCAL_SHIFTS)
)
# The local grid is laid around each of these anchors: the current pose and a pull of the
# paratope onto the epitope (weighted Kabsch).
NUM_ANCHORS = 2
PULL_DISTANCE = 4.0  # Å, the pull puts each epitope residue this far from the paratope
PULL_STAY = 0.1  # weight of keeping the binder in place, relative to all the pulls
PULL_ITERATIONS = 3
NUM_GLOBAL = (1 + TILTS + FIBONACCI_AXES) * SPINS * len(STANDOFFS)
NUM_CANDIDATES = NUM_GLOBAL + NUM_ANCHORS * NUM_LOCAL

# Neighbour cells of a cell list, including the cell itself.
_OFFSETS = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], np.int32
)
_HASH_PRIMES = np.array([73856093, 19349663, 83492791], np.uint32)


def _fibonacci_axes(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = np.arange(n) * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1).astype(np.float32)


def _local_moves() -> tuple[np.ndarray, np.ndarray]:
    """Rotation vectors and shifts of the local poses, identity first."""
    axes = _fibonacci_axes(LOCAL_AXES)
    w = np.concatenate(
        [np.zeros((1, 3))] + [axes * math.radians(a) for a in LOCAL_DEGREES]
    )
    cube = (
        np.array(
            [
                v
                for v in np.ndindex(3, 3, 3)
                if np.count_nonzero(np.array(v) - 1) in (1, 3)
            ]
        )
        - 1.0
    )
    cube = cube / np.linalg.norm(cube, axis=-1, keepdims=True)
    t = np.concatenate([np.zeros((1, 3))] + [cube * d for d in LOCAL_SHIFTS])
    return w.astype(np.float32), t.astype(np.float32)


def _norm(x: Array, axis: int = -1) -> Array:
    """Euclidean norm with a finite gradient at zero."""
    return jnp.sqrt(jnp.sum(x * x, axis=axis) + 1e-12)


def _skew(w: Float[Array, "3"]) -> Float[Array, "3 3"]:
    z = jnp.zeros_like(w[0])
    return jnp.array([[z, -w[2], w[1]], [w[2], z, -w[0]], [-w[1], w[0], z]])


def _fp32_matmul(fn):
    """Run rigid-body matrix multiplications in full float32 rather than GPU TF32."""

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with jax.default_matmul_precision("highest"):
            return fn(*args, **kwargs)

    return wrapped


@_fp32_matmul
def rotation(w: Float[Array, "3"]) -> Float[Array, "3 3"]:
    """The rotation by angle |w| about w (Rodrigues), with finite gradients at w = 0."""
    t2 = w @ w
    small = t2 < 1e-12
    safe = jnp.where(small, 1.0, t2)
    t = jnp.sqrt(safe)
    a = jnp.where(small, 1 - t2 / 6, jnp.sin(t) / t)
    b = jnp.where(small, 0.5 - t2 / 24, (1 - jnp.cos(t)) / safe)
    k = _skew(w)
    return jnp.eye(3) + a * k + b * (k @ k)


@_fp32_matmul
def kabsch(
    p: Float[Array, "N 3"], q: Float[Array, "N 3"], w: Float[Array, " N"]
) -> tuple[Float[Array, "3 3"], Float[Array, "3"]]:
    """The rotation R and translation t minimising sum_i w_i |R p_i + t - q_i|^2."""
    w = w / jnp.sum(w)
    pc, qc = w @ p, w @ q
    h = ((p - pc) * w[:, None]).T @ (q - qc)
    u, _, vt = jnp.linalg.svd(h)
    d = jnp.sign(jnp.linalg.det(vt.T @ u.T))
    r = vt.T @ jnp.diag(jnp.array([1.0, 1.0, d])) @ u.T
    return r, qc - r @ pc


@_fp32_matmul
def _aligning(a: Float[Array, "3"], b: Float[Array, "3"]) -> Float[Array, "3 3"]:
    """A rotation taking the unit vector `a` to the unit vector `b`."""
    v = jnp.cross(a, b)
    c = a @ b
    k = _skew(v)
    general = jnp.eye(3) + k + (k @ k) / jnp.maximum(1 + c, 1e-6)
    # Antiparallel: half a turn about any axis perpendicular to `a`.
    helper = jnp.where(
        jnp.abs(a[0]) < 0.9, jnp.array([1.0, 0, 0]), jnp.array([0, 1.0, 0])
    )
    n = jnp.cross(a, helper)
    n = n / _norm(n)
    flip = 2 * jnp.outer(n, n) - jnp.eye(3)
    return jnp.where(c > -1 + 1e-6, general, flip)


# ----------------------------------------------------------------------------------------
# Clash terms
# ----------------------------------------------------------------------------------------


class Clash(eqx.Module):
    """Clash terms of one binder pose against the target."""

    energy: Float[Array, ""]  # sum of relu(SOFT * (r_a + r_b) - d)^2
    depth: Float[Array, ""]  # deepest severe overlap, max relu(HARD * (r_a + r_b) - d)
    new_severe: Int[Array, ""]  # severe pairs that are not severe at the reference pose


def _pair_terms(x, x_ref, ra, fixed, rb, valid) -> Clash:
    """Clash terms over the pairs (x[i], fixed[i, j]) where `valid[i, j]`."""
    d = _norm(x[:, None] - fixed)
    rsum = ra[:, None] + rb
    soft = jnp.where(valid, jax.nn.relu(SOFT * rsum - d), 0.0)
    hard = jnp.where(valid, HARD * rsum - d, -jnp.inf)
    severe = hard > 0
    if x_ref is None:
        new = jnp.zeros((), jnp.int32)
    else:
        was = _norm(x_ref[:, None] - fixed) < HARD * rsum
        new = jnp.sum(severe & ~was)
    return Clash(jnp.sum(soft * soft), jnp.maximum(hard.max(), 0.0), new)


class CellList(eqx.Module):
    """Target atoms hashed by cell, `capacity` per bucket.

    Cells are wider than the clash cutoff, so every target atom a binder atom can overlap
    lies in one of the 27 cells around it. Atoms are hashed by cell into a fixed table, and
    a query keeps only atoms whose own cell is the one asked for, so hash collisions cost
    capacity but never count a pair twice. `overflow` is set when a bucket had more atoms
    than `capacity`; the dropped atoms would be missed, so callers must not trust the result."""

    table: Int[Array, "H C"]  # target atom indices, -1 padded
    cells: Int[Array, "F 3"]  # the cell of each target atom
    overflow: Bool[Array, ""]
    size: float = eqx.field(static=True)

    @staticmethod
    def _hash(cells: Int[Array, "... 3"], buckets: int) -> Int[Array, "..."]:
        h = cells.astype(jnp.uint32) * jnp.array(_HASH_PRIMES)
        return ((h[..., 0] ^ h[..., 1] ^ h[..., 2]) % jnp.uint32(buckets)).astype(
            jnp.int32
        )

    @classmethod
    def build(
        cls,
        fixed: Float[Array, "F 3"],
        *,
        size: float,
        buckets: int,
        capacity: int,
        mask: Bool[Array, " F"] | None = None,
    ) -> "CellList":
        """Hash the atoms of `fixed` where `mask` is set (default: all)."""
        cells = jnp.floor(fixed / size).astype(jnp.int32)
        bucket = cls._hash(cells, buckets)
        if mask is not None:
            bucket = jnp.where(mask, bucket, buckets)  # past the table: dropped
        order = jnp.argsort(bucket)
        sorted_bucket = bucket[order]
        rank = jnp.arange(len(order)) - jnp.searchsorted(sorted_bucket, sorted_bucket)
        table = (
            jnp.full((buckets, capacity), -1, jnp.int32)
            .at[sorted_bucket, rank]
            .set(order.astype(jnp.int32), mode="drop")
        )
        overflow = ((rank >= capacity) & (sorted_bucket < buckets)).any()
        return cls(table, cells, overflow, size)

    def neighbours(
        self, x: Float[Array, "M 3"]
    ) -> tuple[Int[Array, "M N"], Bool[Array, "M N"]]:
        """Target atoms in the 27 cells around each of `x`, and which slots are real."""
        cells = (
            jnp.floor(x / self.size).astype(jnp.int32)[:, None] + _OFFSETS
        )  # [M,27,3]
        idx = self.table[self._hash(cells, self.table.shape[0])]  # [M,27,C]
        own = self.cells[jnp.maximum(idx, 0)]
        valid = (idx >= 0) & (own == cells[:, :, None]).all(-1)
        return jnp.maximum(idx, 0).reshape(len(x), -1), valid.reshape(len(x), -1)


# ----------------------------------------------------------------------------------------
# The guide
# ----------------------------------------------------------------------------------------


class _Scene(eqx.Module):
    """The target of one guide call: its atoms, cell list and epitope."""

    fixed: Float[Array, "F 3"]
    cells: CellList
    epitope: Float[Array, "n m 3"]
    centre: Float[Array, "3"]  # epitope centre
    normal: Float[Array, "3"]  # outward surface normal at the epitope


class EpitopeGuide(eqx.Module):
    """Rigid-body guidance of a binder onto an epitope; call it on a clean estimate x0.

    Build it with `epitope_guide(model.atoms(features), ...)`, or inside `jit` with
    `EpitopeGuide.from_atoms(model.atoms(features), ...)`. Indices count atoms of the
    sampler's coordinates, and the masks mark which of the indexed slots are real atoms."""

    moving: Int[Array, " M"]  # binder atom slots
    moving_mask: Bool[Array, " M"]
    fixed: Int[Array, " F"]  # target atom slots
    fixed_mask: Bool[Array, " F"]
    ra: Float[Array, " M"]
    rb: Float[Array, " F"]
    paratope: Int[Array, " P"]  # paratope atom slots, as indices into `moving`
    paratope_mask: Bool[Array, " P"]
    groups: Int[
        Array, "n m"
    ]  # atoms of each epitope residue, indices into `fixed`, -1 pad
    k: int = eqx.field(static=True)
    n_tip: int = eqx.field(static=True)
    gate: float = eqx.field(static=True)
    clash: str = eqx.field(static=True)
    cell_size: float = eqx.field(static=True)
    buckets: int = eqx.field(static=True)
    capacity: int = eqx.field(static=True)
    iterations: int = eqx.field(static=True)
    search_batch: int = eqx.field(static=True)
    displacement: float = eqx.field(static=True)
    miss_weight: float = eqx.field(static=True)

    @classmethod
    def from_atoms(
        cls,
        atoms: AtomInfo,
        *,
        binder_length: int,
        binder_atoms: int,
        paratope_tokens,
        epitope_tokens,
        paratope_atoms: int,
        epitope_atoms: int = 24,
        min_fraction: float = 0.5,
        gate: float = 5.0,
        clash: str = "cell",
        buckets: int = 2**15,
        capacity: int = 16,
        iterations: int = 40,
        search_batch: int = 64,
        displacement: float = 0.0,
        miss_weight: float = 0.0,
    ) -> "EpitopeGuide":
        """Build a guide inside `jit` from `AtomInfo` (e.g. `model.atoms(features)`).
        All real atoms must be heavy atoms.

        The binder is the first `binder_length` tokens and its atoms lie in the first
        `binder_atoms` slots; every other real atom is target. `paratope_tokens` and
        `epitope_tokens` are token indices, and `paratope_atoms` and `epitope_atoms` bound
        how many atoms the paratope and each epitope residue have. The other arguments are
        as for `epitope_guide`."""
        token = atoms.token.astype(jnp.int32)
        number = jnp.clip(atoms.element.astype(jnp.int32), 0, len(_RADII) - 1)
        real = atoms.mask.astype(bool)
        radius = jnp.array(_RADII)[number]
        binder = token < binder_length
        moving = jnp.arange(binder_atoms, dtype=jnp.int32)
        moving_mask = real[:binder_atoms] & binder[:binder_atoms]
        fixed_mask = real & ~binder
        is_paratope = moving_mask & jnp.isin(
            token[:binder_atoms], jnp.array(paratope_tokens, jnp.int32)
        )
        paratope = jnp.nonzero(is_paratope, size=paratope_atoms, fill_value=0)[0]
        paratope_mask = jnp.arange(paratope_atoms) < is_paratope.sum()
        epitope = list(dict.fromkeys(int(t) for t in epitope_tokens))

        def members(t):
            return jnp.nonzero(
                fixed_mask & (token == t), size=epitope_atoms, fill_value=-1
            )[0]

        groups = jnp.stack([members(t) for t in epitope]).astype(jnp.int32)
        cutoff = SOFT * 2 * float(_RADII.max())
        return cls(
            moving=moving,
            moving_mask=moving_mask,
            fixed=jnp.arange(len(token), dtype=jnp.int32),
            fixed_mask=fixed_mask,
            ra=radius[:binder_atoms],
            rb=radius,
            paratope=paratope.astype(jnp.int32),
            paratope_mask=paratope_mask,
            groups=groups,
            k=max(1, math.ceil(min_fraction * len(epitope))),
            n_tip=max(1, math.ceil(TIP_FRACTION * paratope_atoms)),
            gate=gate,
            clash=clash,
            cell_size=1.02 * cutoff + 1e-3,
            buckets=buckets,
            capacity=capacity,
            iterations=iterations,
            search_batch=search_batch,
            displacement=displacement,
            miss_weight=miss_weight,
        )

    def _centre(self, x: Float[Array, "M 3"]) -> Float[Array, "3"]:
        """The centroid of the binder's real atoms."""
        w = self.moving_mask.astype(x.dtype)
        return (x * w[:, None]).sum(0) / jnp.maximum(w.sum(), 1.0)

    def _rmsd2(self, y, x) -> Float[Array, ""]:
        """The mean squared displacement of the binder's real atoms from `x` to `y`."""
        w = self.moving_mask.astype(y.dtype)
        return (jnp.sum((y - x) ** 2, -1) * w).sum() / jnp.maximum(w.sum(), 1.0)

    # -- terms of one binder pose ---------------------------------------------------------

    @_fp32_matmul
    def _scene(self, x0: Float[Array, "A 3"]) -> _Scene:
        fixed = x0[self.fixed]
        valid = self.groups >= 0
        # Padding repeats each residue's first atom, which leaves its minimum distance
        # unchanged and keeps every coordinate finite.
        epitope = fixed[jnp.where(valid, self.groups, self.groups[:, :1])]
        centres = (epitope * valid[..., None]).sum(1) / valid.sum(1, keepdims=True)
        centre = centres.mean(0)
        # Outward normal: the smallest principal axis of nearby target atoms, pointing
        # away from the target's centre; the centre-to-epitope direction if degenerate.
        real = self.fixed_mask.astype(jnp.float32)
        w = (_norm(fixed - centre) <= NORMAL_RADIUS).astype(jnp.float32) * real
        mean = (fixed * w[:, None]).sum(0) / jnp.maximum(w.sum(), 1.0)
        diff = (fixed - mean) * w[:, None]
        values, vectors = jnp.linalg.eigh(diff.T @ diff / jnp.maximum(w.sum(), 1.0))
        outward = centre - (fixed * real[:, None]).sum(0) / jnp.maximum(real.sum(), 1.0)
        outward = jnp.where(_norm(outward) > 1e-3, outward, jnp.array([0.0, 0, 1]))
        outward = outward / _norm(outward)
        normal = vectors[:, 0] * jnp.sign(vectors[:, 0] @ outward + 1e-12)
        ok = (w.sum() >= 10) & (values[1] > 1e-6) & jnp.isfinite(normal).all()
        normal = jnp.where(ok, normal / _norm(normal), outward)
        cells = CellList.build(
            fixed,
            size=self.cell_size,
            buckets=self.buckets,
            capacity=self.capacity,
            mask=self.fixed_mask,
        )
        return _Scene(fixed, cells, epitope, centre, normal)

    def clash_terms(self, scene: _Scene, x, x_ref=None) -> Clash:
        """Clash terms of the binder at `x`, and new severe pairs relative to `x_ref`."""
        if self.clash == "dense":
            valid = self.moving_mask[:, None] & self.fixed_mask[None]
            return _pair_terms(
                x, x_ref, self.ra, scene.fixed[None], self.rb[None], valid
            )
        if self.clash == "cell":
            idx, valid = scene.cells.neighbours(x)
            valid = valid & self.moving_mask[:, None]
            return _pair_terms(x, x_ref, self.ra, scene.fixed[idx], self.rb[idx], valid)
        raise ValueError(f"clash must be 'cell' or 'dense', not {self.clash!r}")

    def epitope_distances(self, scene: _Scene, x) -> Float[Array, " n"]:
        """The distance from each epitope residue to the nearest paratope atom."""
        d = _norm(scene.epitope[:, :, None] - x[self.paratope])
        return jnp.where(self.paratope_mask, d, jnp.inf).min((1, 2))

    def missing(self, scene: _Scene, x) -> Int[Array, ""]:
        """How many more epitope residues need a paratope atom within `gate` Å."""
        reached = jnp.sum(self.epitope_distances(scene, x) <= self.gate)
        return jnp.maximum(self.k - reached, 0)

    def satisfied(self, scene: _Scene, x) -> Bool[Array, ""]:
        return self.missing(scene, x) == 0

    def energy(self, scene: _Scene, x, clash: Clash | None = None) -> Float[Array, ""]:
        d = jnp.sort(self.epitope_distances(scene, x))[: self.k]
        clash = self.clash_terms(scene, x) if clash is None else clash
        return 0.5 * jnp.sum(jax.nn.relu(d - TARGET) ** 2) + CLASH_WEIGHT * clash.energy

    # -- moves ----------------------------------------------------------------------------

    @_fp32_matmul
    def refine(self, scene: _Scene, x, iterations: int):
        """Rigid gradient descent on the energy, `iterations` steps at most.

        Each step reduces the atomic gradient to a translation and a rotation about the
        centroid, and tries ten step sizes 1, 1/2, ..., 1/512 at once. The first that
        lowers the energy without a new severe pair or a deeper overlap is taken. It stops
        when no step is accepted or the request is met."""
        m = self.moving_mask.sum()
        scales = 0.5 ** jnp.arange(10.0)

        def pose(x, w, t):
            c = self._centre(x)
            return (x - c) @ rotation(w).T + c + t

        def body(state):
            x, i, _ = state
            clash = self.clash_terms(scene, x)
            e, (gw, gt) = jax.value_and_grad(
                lambda p: self.energy(scene, pose(x, *p)), argnums=0
            )((jnp.zeros(3), jnp.zeros(3)))
            r = (x - self._centre(x)) * self.moving_mask[:, None]
            inertia = jnp.sum(r * r) * jnp.eye(3) - r.T @ r
            t = -0.2 * gt / self.k
            t = t * 0.5 / jnp.maximum(_norm(t), 0.5)
            w = -0.15 * m / self.k * jnp.linalg.solve(inertia + 1e-3 * jnp.eye(3), gw)
            w = w * 0.03 / jnp.maximum(_norm(w), 0.03)

            def trial(s):
                y = pose(x, s * w, s * t)
                c = self.clash_terms(scene, y, x)
                return y, self.energy(scene, y, c), c

            ys, es, cs = jax.vmap(trial)(scales)
            ok = (
                (cs.new_severe == 0)
                & (cs.depth <= clash.depth + 1e-6)
                & (es < e - 1e-7)
            )
            ok = ok & ~self.satisfied(scene, x)
            moved = ok.any()
            x = jnp.where(moved, ys[jnp.argmax(ok)], x)
            return x, i + 1, moved

        x, _, _ = jax.lax.while_loop(
            lambda s: (s[1] < iterations) & s[2], body, (x, 0, jnp.array(True))
        )
        return x

    @_fp32_matmul
    def _face_and_tip(self, x):
        """The paratope's face direction (from the binder's centre to the paratope's) and
        its tip, the mean of the paratope atoms furthest along the face."""
        para = x[self.paratope]
        w = self.paratope_mask.astype(x.dtype)
        centre = (para * w[:, None]).sum(0) / jnp.maximum(w.sum(), 1.0)
        face = centre - self._centre(x)
        face = face / _norm(face)
        reach = jnp.where(self.paratope_mask, para @ face, -jnp.inf)
        _, top = jax.lax.top_k(reach, self.n_tip)
        n_actual = jnp.maximum(jnp.ceil(TIP_FRACTION * w.sum()).astype(jnp.int32), 1)
        keep = (
            (jnp.arange(self.n_tip) < n_actual) & self.paratope_mask[top]
        ).astype(x.dtype)
        tip = (para[top] * keep[:, None]).sum(0) / jnp.maximum(keep.sum(), 1.0)
        return face, tip

    @_fp32_matmul
    def pull(self, scene: _Scene, x):
        """A rough pose with the paratope on the epitope, as a rotation and translation.

        Each epitope residue is paired with its nearest paratope atom, whose target is
        `PULL_DISTANCE` Å from the residue's nearest atom towards it; every binder atom
        also keeps its place with a total weight `PULL_STAY` times that of the pulls. The
        weighted Kabsch fit of both is repeated `PULL_ITERATIONS` times, re-pairing the
        atoms of the moved binder, and is blind to clashes."""
        n = len(self.groups)
        real = self.moving_mask.astype(x.dtype)
        stay = real * PULL_STAY * n / jnp.maximum(real.sum(), 1.0)
        weights = jnp.concatenate([jnp.ones(n), stay])
        r, t = jnp.eye(3), jnp.zeros(3)
        for _ in range(PULL_ITERATIONS):
            y = x @ r.T + t
            para = y[self.paratope]
            d = _norm(scene.epitope[:, :, None] - para)  # [n, atoms, paratope]
            d = jnp.where(self.paratope_mask, d, jnp.inf)
            flat = d.reshape(n, -1).argmin(-1)
            atom, near = jnp.unravel_index(flat, d.shape[1:])
            e = scene.epitope[jnp.arange(n), atom]
            pa = para[near]
            away = (pa - e) / jnp.maximum(_norm(pa - e), 1e-6)[:, None]
            source = jnp.concatenate([x[self.paratope][near], x])
            target = jnp.concatenate([e + PULL_DISTANCE * away, x])
            r, t = kabsch(source, target, weights)
        return r, t

    @_fp32_matmul
    def candidates(self, scene: _Scene, x):
        """The search's poses as rotations and translations: x' = x @ R.T + t.

        Global poses first. Each turns the paratope's face to point along minus an
        approach axis, spins it about the axis and puts the paratope tip at a stand-off
        from the epitope centre along the axis. The axes are the outward normal, `TILTS`
        tilts of it and `FIBONACCI_AXES` directions over the sphere.

        Local poses follow, around each of two anchors: the current pose and `pull`.
        About an anchor they are every combination of a small rotation about the
        binder's centre (`LOCAL_DEGREES` about `LOCAL_AXES` axes, or none) and a small
        shift (`LOCAL_SHIFTS` along `LOCAL_DIRECTIONS`, or none), so the search can make
        a small move from a sensible pose when one meets the request."""
        face, tip = self._face_and_tip(x)
        base = scene.normal
        helper = jnp.where(
            jnp.abs(base[0]) < 0.9, jnp.array([1.0, 0, 0]), jnp.array([0, 1.0, 0])
        )
        e1 = jnp.cross(base, helper)
        e1 = e1 / _norm(e1)
        e2 = jnp.cross(base, e1)
        theta = math.radians(TILT_DEGREES)
        phis = 2 * jnp.pi * jnp.arange(TILTS) / TILTS
        tilts = math.cos(theta) * base + math.sin(theta) * (
            jnp.cos(phis)[:, None] * e1 + jnp.sin(phis)[:, None] * e2
        )
        axes = jnp.concatenate(
            [base[None], tilts, jnp.array(_fibonacci_axes(FIBONACCI_AXES))]
        )
        spins = 2 * jnp.pi * jnp.arange(SPINS) / SPINS

        def per_axis(u):
            align = _aligning(face, -u)
            rs = jax.vmap(lambda a: rotation(a * u) @ align)(spins)  # [spin,3,3]
            ts = scene.centre + jnp.array(STANDOFFS)[:, None] * u  # [stand,3]
            t = ts[None] - jnp.einsum("sij,j->si", rs, tip)[:, None]  # [spin,stand,3]
            r = jnp.broadcast_to(rs[:, None], (SPINS, len(STANDOFFS), 3, 3))
            return r, t

        r, t = jax.vmap(per_axis)(axes)
        rs, ts = [r.reshape(-1, 3, 3)], [t.reshape(-1, 3)]

        w, shift = _local_moves()
        r_local = jax.vmap(rotation)(jnp.array(w))  # [rot,3,3]
        c = self._centre(x)
        anchors = [
            (jnp.eye(3), jnp.zeros(3)),
            self.pull(scene, x),
        ]
        for ra, ta in anchors:
            ca = ra @ c + ta  # the binder's centre at the anchor
            # Rotate the anchored binder about its centre, then shift it.
            r = r_local @ ra  # [rot,3,3]
            t = (r_local @ (ta - ca) + ca)[:, None] + jnp.array(shift)[None]
            rs.append(
                jnp.broadcast_to(r[:, None], (*t.shape[:2], 3, 3)).reshape(-1, 3, 3)
            )
            ts.append(t.reshape(-1, 3))
        return jnp.concatenate(rs), jnp.concatenate(ts)

    @_fp32_matmul
    def search(self, scene: _Scene, x):
        """Score every candidate pose and keep the lowest-scoring one without a severe
        overlap, if it scores lower than the current pose (infinite if the current pose
        overlaps severely). The score is the energy plus `displacement` times the squared
        RMSD from `x` plus `miss_weight` times the epitope residues the pose is short of
        the request."""
        rs, ts = self.candidates(scene, x)

        def score(rt):
            y = jnp.einsum("mj,ij->mi", x, rt[0], precision="highest") + rt[1]
            c = self.clash_terms(scene, y)
            e = self.energy(scene, y, c) + self.displacement * self._rmsd2(y, x)
            e = e + self.miss_weight * self.missing(scene, y)
            return jnp.where(c.depth > 0, jnp.inf, e)

        es = jax.lax.map(score, (rs, ts), batch_size=self.search_batch)
        c = self.clash_terms(scene, x)
        e = self.energy(scene, x, c) + self.miss_weight * self.missing(scene, x)
        current = jnp.where(c.depth > 0, jnp.inf, e)
        best = jnp.argmin(es)
        moved = jnp.einsum("mj,ij->mi", x, rs[best], precision="highest") + ts[best]
        return jnp.where(es[best] < current, moved, x)

    @_fp32_matmul
    def __call__(self, x0: Float[Array, "A 3"]) -> Float[Array, "A 3"]:
        """Return x0 with the binder moved to meet the request: refine, search, refine.
        A sample that meets it already, or whose cell list overflowed, is unchanged."""
        scene = self._scene(x0)
        x = x0[self.moving]
        skip = self.satisfied(scene, x)
        if self.clash == "cell":
            skip = skip | scene.cells.overflow

        def move(x):
            y = self.refine(scene, x, self.iterations)
            return jax.lax.cond(
                self.satisfied(scene, y),
                lambda z: z,
                lambda z: self.refine(scene, self.search(scene, z), self.iterations),
                y,
            )

        y = jax.lax.cond(skip, lambda z: z, move, x)
        # Only real binder atoms move: the binder's slots may hold target atoms or padding.
        y = jnp.where(self.moving_mask[:, None], y, x)
        return x0.at[self.moving].set(y)


def epitope_guide(
    atoms: AtomInfo,
    *,
    moving_tokens,
    paratope_tokens,
    epitope_tokens,
    min_fraction: float = 0.5,
    gate: float = 5.0,
    clash: str = "cell",
    buckets: int = 2**15,
    capacity: int = 16,
    iterations: int = 40,
    search_batch: int = 64,
    displacement: float = 0.0,
    miss_weight: float = 0.0,
) -> EpitopeGuide:
    """Build an `EpitopeGuide` from `AtomInfo` (e.g. `model.atoms(features)`).

    `moving_tokens` are the binder, which moves; every other real atom is target.
    `paratope_tokens` (within the binder) and `epitope_tokens` (within the target) are
    token indices. The request is met when at least `max(1, ceil(min_fraction * n))` of
    the `n` epitope residues have a heavy atom within `gate` Å of a paratope atom.
    `displacement` weighs the search's penalty on the squared RMSD (Å^2) of the binder's
    move; 0 ranks candidates by energy alone. `miss_weight` weighs the search's penalty
    on the number of epitope residues a pose is short of the request."""
    token = np.asarray(atoms.token)
    number = np.asarray(atoms.element)
    mask = np.asarray(atoms.mask) > 0
    if (number[mask] == 1).any():
        raise ValueError("epitope guidance expects heavy atoms only")
    is_moving = np.isin(token, np.asarray(moving_tokens)) & mask
    moving = np.flatnonzero(is_moving)
    fixed = np.flatnonzero(~is_moving & mask)
    if not len(moving) or not len(fixed):
        raise ValueError("both the binder and the target need atoms")
    paratope = np.flatnonzero(np.isin(token[moving], np.asarray(paratope_tokens)))
    if not len(paratope):
        raise ValueError("the paratope selects no binder atom")
    epitope = list(dict.fromkeys(int(t) for t in epitope_tokens))
    members = [np.flatnonzero(token[fixed] == t) for t in epitope]
    if any(len(m) == 0 for m in members):
        raise ValueError("every epitope token must be a target token with atoms")
    width = max(len(m) for m in members)
    groups = np.full((len(members), width), -1, np.int32)
    for i, m in enumerate(members):
        groups[i, : len(m)] = m
    radius = np.array(
        [VDW_RADII.get(int(z), DEFAULT_RADIUS) for z in number], np.float32
    )
    ra, rb = radius[moving], radius[fixed]
    cutoff = SOFT * float(ra.max() + rb.max())
    return EpitopeGuide(
        moving=jnp.array(moving, jnp.int32),
        moving_mask=jnp.ones(len(moving), bool),
        fixed=jnp.array(fixed, jnp.int32),
        fixed_mask=jnp.ones(len(fixed), bool),
        ra=jnp.array(ra),
        rb=jnp.array(rb),
        paratope=jnp.array(paratope, jnp.int32),
        paratope_mask=jnp.ones(len(paratope), bool),
        groups=jnp.array(groups),
        k=max(1, math.ceil(min_fraction * len(members))),
        n_tip=max(1, math.ceil(TIP_FRACTION * len(paratope))),
        gate=gate,
        clash=clash,
        cell_size=1.02 * cutoff + 1e-3,
        buckets=buckets,
        capacity=capacity,
        iterations=iterations,
        search_batch=search_batch,
        displacement=displacement,
        miss_weight=miss_weight,
    )


# ----------------------------------------------------------------------------------------
# Sampler integration
# ----------------------------------------------------------------------------------------


def guidance_levels(
    settings: SamplerSettings,
    *,
    first: int = 0,
    last: int | None = None,
    every: int = 1,
    max_level: float | None = None,
) -> Float[Array, " G"]:
    """The noise levels `t_hat` at which the sampler with `settings` calls the denoiser on
    steps `first, first + every, ...` up to `last` (counted from 0; default: the last
    step), keeping only those at most `max_level` Å if given.

    A rigid move of the binder has little effect on the sample at high noise, where the
    next clean estimate returns to the model's own pose, so `max_level` starts guidance
    at a noise level rather than a step and holds when the number of steps changes."""
    sigmas = np.asarray(settings.sigmas, np.float32)
    gammas = np.where(sigmas[1:] > settings.gamma_min, settings.gamma_0, 0.0)
    t_hat = (sigmas[:-1] * (1 + gammas)).astype(np.float32)
    end = None if last is None else last + 1
    levels = t_hat[first:end:every]
    if max_level is not None:
        levels = levels[levels <= max_level]
    return jnp.array(levels)


class GuidedDenoise(eqx.Module):
    """A `Denoise` whose clean estimate is passed through `guide` at the noise levels in
    `levels` (see `guidance_levels`) and returned unchanged at every other level."""

    denoise: Denoise
    guide: EpitopeGuide
    levels: Float[Array, " G"]

    def __call__(
        self, x: Float[Array, "A 3"], sigma: Float[Array, ""], *args
    ) -> Float[Array, "A 3"]:
        x0 = self.denoise(x, sigma, *args)
        active = jnp.any(jnp.abs(sigma - self.levels) <= 1e-5 * self.levels)
        return jax.lax.cond(
            active,
            lambda guide, y: guide(jax.lax.stop_gradient(y)),
            lambda guide, y: y,
            self.guide,
            x0,
        )


def guide_sampler(
    sampler: StructureSampler,
    guide: EpitopeGuide,
    *,
    first: int = 0,
    last: int | None = None,
    every: int = 1,
    max_level: float | None = None,
) -> StructureSampler:
    """Return `sampler` with its denoiser wrapped by `GuidedDenoise` for `guide` at the
    selected noise levels of `sampler.settings`."""
    levels = guidance_levels(
        sampler.settings, first=first, last=last, every=every, max_level=max_level
    )
    return eqx.tree_at(
        lambda s: s.denoise, sampler, GuidedDenoise(sampler.denoise, guide, levels)
    )
