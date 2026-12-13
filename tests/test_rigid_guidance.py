import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jfold.sampling.core import Noise, SamplerSettings, integrate
from jfold.sampling.structure import StructureSampler

from mosaic.rigid_guidance import (
    NUM_CANDIDATES,
    EpitopeGuide,
    GuidedDenoise,
    epitope_guide,
    guidance_levels,
    guide_sampler,
    kabsch,
    rotation,
)
from mosaic.structure_prediction import AtomInfo

ATOMS_PER_TOKEN = 4
CARBON = 6  # atomic number of carbon


def _blob(radius: float, centre) -> np.ndarray:
    """Points on a 1.9 Å lattice inside a sphere, in lattice order."""
    n = int(radius // 1.9)
    g = np.arange(-n, n + 1) * 1.9
    p = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return (p[np.linalg.norm(p, axis=-1) <= radius] + np.asarray(centre)).astype(
        np.float32
    )


def _scene():
    """A binder (tokens first) touching an antigen at +x, with its paratope facing the
    epitope. Returns the native coordinates, features and both token sets."""
    binder = _blob(6.0, (9.5 + 3.5 + 5.7, 0, 0))  # 3.5 Å gap to the antigen
    antigen = _blob(10.0, (0, 0, 0))
    n_binder = len(binder) // ATOMS_PER_TOKEN * ATOMS_PER_TOKEN
    n_antigen = len(antigen) // ATOMS_PER_TOKEN * ATOMS_PER_TOKEN
    x = np.concatenate([binder[:n_binder], antigen[:n_antigen]])
    token = np.arange(len(x)) // ATOMS_PER_TOKEN
    binder_tokens = np.arange(n_binder // ATOMS_PER_TOKEN)
    antigen_tokens = np.arange(len(binder_tokens), token.max() + 1)
    centres = np.stack([x[token == t].mean(0) for t in range(token.max() + 1)])
    contact = np.array([10.0, 0, 0])
    epitope = antigen_tokens[
        np.argsort(np.linalg.norm(centres[antigen_tokens] - contact, axis=-1))[:4]
    ]
    paratope = binder_tokens[
        np.argsort(np.linalg.norm(centres[binder_tokens] - contact, axis=-1))[:6]
    ]
    atoms = AtomInfo(
        token=jnp.array(token, jnp.int32),
        element=jnp.full(len(x), CARBON, jnp.int32),
        mask=jnp.ones(len(x), bool),
    )
    return jnp.array(x), atoms, binder_tokens, paratope, epitope


def _guide(atoms, binder, paratope, epitope, **kw):
    return epitope_guide(
        atoms,
        moving_tokens=binder,
        paratope_tokens=paratope,
        epitope_tokens=epitope,
        **{"min_fraction": 0.5, **kw},
    )


def _move(guide, x0, w, t):
    """x0 with the binder rotated by `w` about its centre and translated by `t`."""
    b = x0[guide.moving]
    c = b.mean(0)
    return x0.at[guide.moving].set(
        (b - c) @ rotation(jnp.array(w)).T + c + jnp.array(t)
    )


@eqx.filter_jit
def _apply(guide, x):
    return guide(x)


@eqx.filter_jit
def _refine(guide, scene, x):
    return guide.refine(scene, x, 40)


def test_native_pose_satisfied_and_unchanged():
    x0, features, binder, paratope, epitope = _scene()
    guide = _guide(features, binder, paratope, epitope)
    scene = guide._scene(x0)
    assert guide.satisfied(scene, x0[guide.moving])
    assert guide.clash_terms(scene, x0[guide.moving]).depth == 0
    np.testing.assert_array_equal(_apply(guide, x0), x0)


@pytest.mark.parametrize("buckets", [2**15, 16])
def test_cell_list_matches_dense(buckets):
    # 16 buckets force many hash collisions, which must not double count pairs.
    x0, features, binder, paratope, epitope = _scene()
    cell = _guide(features, binder, paratope, epitope, buckets=buckets, capacity=256)
    dense = _guide(features, binder, paratope, epitope, clash="dense")
    scene = cell._scene(x0)
    assert not scene.cells.overflow
    rng = np.random.default_rng(0)
    for _ in range(8):
        w, t = (
            rng.normal(size=3) * 0.3,
            rng.normal(size=3) - np.array([2.5, 0, 0]),
        )
        x = _move(cell, x0, w, t)[cell.moving]
        ref = x0[cell.moving]
        a, b = cell.clash_terms(scene, x, ref), dense.clash_terms(scene, x, ref)
        assert a.energy > 0
        np.testing.assert_allclose(a.energy, b.energy, rtol=1e-5)
        np.testing.assert_allclose(a.depth, b.depth, rtol=1e-6)
        assert a.new_severe == b.new_severe
        ga = jax.grad(lambda y: cell.energy(scene, y))(x)
        gb = jax.grad(lambda y: dense.energy(scene, y))(x)
        np.testing.assert_allclose(ga, gb, rtol=1e-4, atol=1e-4)


def test_overflow_leaves_sample_unchanged():
    x0, features, binder, paratope, epitope = _scene()
    guide = _guide(features, binder, paratope, epitope, capacity=1)
    x = _move(guide, x0, [0, 0, 0], [8.0, 0, 0])
    assert guide._scene(x).cells.overflow
    assert not guide.satisfied(guide._scene(x), x[guide.moving])
    np.testing.assert_array_equal(_apply(guide, x), x)


def test_refine_lowers_energy_without_new_severe_pairs():
    x0, features, binder, paratope, epitope = _scene()
    guide = _guide(features, binder, paratope, epitope)
    x = _move(guide, x0, [0, 0.2, 0], [4.0, 1.0, 0])
    scene = guide._scene(x)
    start = x[guide.moving]
    y = _refine(guide, scene, start)
    assert guide.energy(scene, y) < guide.energy(scene, start)
    assert guide.clash_terms(scene, y, start).new_severe == 0


@pytest.mark.parametrize("clash", ["cell", "dense"])
def test_recovers_binder_on_the_far_side(clash):
    x0, features, binder, paratope, epitope = _scene()
    guide = _guide(features, binder, paratope, epitope, clash=clash)
    # Turn the binder away and put it beside the antigen, off the epitope.
    x = _move(guide, x0, [0, 0, 2.0], [-12.0, 14.0, 0])
    scene = guide._scene(x)
    assert not guide.satisfied(scene, x[guide.moving])
    y = _apply(guide, x)
    np.testing.assert_array_equal(y[guide.fixed], x[guide.fixed])
    moved = y[guide.moving]
    assert guide.satisfied(scene, moved)
    assert guide.clash_terms(scene, moved).depth == 0
    # The binder moved rigidly: its internal distances are unchanged.
    d = lambda z: jnp.linalg.norm(z[:, None] - z[None], axis=-1)
    np.testing.assert_allclose(d(moved), d(x[guide.moving]), atol=1e-3)


def test_displacement_penalty_prefers_a_nearer_pose():
    x0, features, binder, paratope, epitope = _scene()
    x = _move(
        _guide(features, binder, paratope, epitope), x0, [0, 0, 2.0], [-12.0, 14.0, 0]
    )
    moves = []
    for weight in (0.0, 1.0):
        guide = _guide(features, binder, paratope, epitope, displacement=weight)
        scene = guide._scene(x)
        y = guide.search(scene, x[guide.moving])
        assert guide.clash_terms(scene, y).depth == 0
        moves.append(float(jnp.sqrt(jnp.mean(jnp.sum((y - x[guide.moving]) ** 2, -1)))))
    assert moves[1] < moves[0]


def test_miss_weight_prefers_poses_that_meet_the_request():
    x0, features, binder, paratope, epitope = _scene()
    x = _move(
        _guide(features, binder, paratope, epitope), x0, [0, 0, 2.0], [-12.0, 14.0, 0]
    )
    # A displacement weight this large makes the nearest clash-free pose win on its own.
    kw = {"displacement": 10.0, "min_fraction": 1.0}
    near = _guide(features, binder, paratope, epitope, **kw)
    met = _guide(features, binder, paratope, epitope, miss_weight=1e6, **kw)
    scene = near._scene(x)
    assert not near.satisfied(scene, near.search(scene, x[near.moving]))
    assert met.satisfied(scene, met.search(scene, x[met.moving]))


def test_search_makes_a_small_move_when_one_meets_the_request():
    x0, features, binder, paratope, epitope = _scene()
    guide = _guide(
        features,
        binder,
        paratope,
        epitope,
        min_fraction=1.0,
        displacement=1.0,
        miss_weight=1e6,
    )
    x = _move(guide, x0, [0, 0, 0.3], [2.0, 3.0, 0])
    scene = guide._scene(x)
    start = x[guide.moving]
    assert not guide.satisfied(scene, start)
    rs, _ = guide.candidates(scene, start)
    assert len(rs) == NUM_CANDIDATES
    y = guide.search(scene, start)
    assert guide.satisfied(scene, y)
    assert jnp.sqrt(jnp.mean(jnp.sum((y - start) ** 2, -1))) < 6.0


def _padded(x, atoms, binder, extra_slots=37, extra_atoms=11):
    """The scene laid out as models that rebuild the binder do: its real atoms first, the
    target's next (inside the binder's slot range), then padding with junk coordinates and
    token 0. Returns the coordinates, padded `AtomInfo` and the binder's slot count."""
    token = np.asarray(atoms.token)
    n_binder = int(np.isin(token, binder).sum())
    pad = extra_slots + extra_atoms
    junk = np.random.default_rng(1).normal(size=(pad, 3)).astype(np.float32) * 5
    coords = jnp.concatenate([x, jnp.array(junk)])
    tokens = np.concatenate([token, np.zeros(pad, np.int32)])
    real = np.arange(len(tokens)) < len(token)
    element = np.where(real, CARBON, 0).astype(np.int32)
    return (
        coords,
        AtomInfo(
            token=jnp.array(tokens),
            element=jnp.array(element),
            mask=jnp.array(real),
        ),
        n_binder + extra_slots,
    )


@pytest.mark.parametrize("clash", ["cell", "dense"])
def test_from_atoms_with_padding_matches_epitope_guide(clash):
    x0, atoms, binder, paratope, epitope = _scene()
    kw = {
        "min_fraction": 1.0,
        "displacement": 0.05,
        "miss_weight": 100.0,
        "clash": clash,
    }
    guide = _guide(atoms, binder, paratope, epitope, **kw)
    x = _move(guide, x0, [0, 0, 2.0], [-12.0, 14.0, 0])
    coords, padded_atoms, slots = _padded(x, atoms, binder)

    @eqx.filter_jit
    def padded_guide(coords, atom_info):
        g = EpitopeGuide.from_atoms(
            atom_info,
            binder_length=len(binder),
            binder_atoms=slots,
            paratope_tokens=paratope,
            epitope_tokens=epitope,
            # Over-pad paratope_atoms to verify n_tip still uses the actual paratope size.
            paratope_atoms=len(guide.paratope) + 25,
            **kw,
        )
        return g(coords)

    expected = _apply(guide, x)
    assert not jnp.allclose(expected, x)  # the guide moved the binder
    got = padded_guide(coords, padded_atoms)
    np.testing.assert_allclose(got[: len(x)], expected, atol=1e-3)
    np.testing.assert_array_equal(got[len(x) :], coords[len(x) :])  # padding kept


def test_kabsch_recovers_a_rigid_transform():
    rng = np.random.default_rng(0)
    p = jnp.array(rng.normal(size=(20, 3)) * 5, jnp.float32)
    r_true = rotation(jnp.array([0.4, -1.1, 0.7]))
    t_true = jnp.array([3.0, -2.0, 5.0])
    r, t = kabsch(p, p @ r_true.T + t_true, jnp.ones(20))
    np.testing.assert_allclose(r, r_true, atol=1e-4)
    np.testing.assert_allclose(t, t_true, atol=1e-3)


def test_pull_brings_the_paratope_to_the_epitope():
    x0, features, binder, paratope, epitope = _scene()
    guide = _guide(features, binder, paratope, epitope, min_fraction=1.0)
    x = _move(guide, x0, [0, 0, 0.4], [6.0, 4.0, 0])
    scene = guide._scene(x)
    start = x[guide.moving]
    r, t = guide.pull(scene, start)
    pulled = start @ r.T + t
    before = guide.epitope_distances(scene, start)
    after = guide.epitope_distances(scene, pulled)
    assert after.max() < 6.0 < before.max()


def test_guidance_levels_match_the_sampler():
    """`guidance_levels` gives exactly the noise levels the sampler passes the denoiser."""
    settings = SamplerSettings(sigmas=np.geomspace(160.0, 4e-4, 21).astype(np.float32))
    seen = []

    def record(x, sigma):
        jax.debug.callback(lambda s: seen.append(float(s)), sigma)
        return x * 0

    noise = Noise.draw(jax.random.key(0), num_steps=20, num_atoms=5)
    jax.block_until_ready(integrate(eqx.Partial(record), jnp.ones(5), settings, noise))
    levels = guidance_levels(settings, first=0, last=19)
    np.testing.assert_allclose(seen, levels, rtol=1e-6)
    np.testing.assert_array_equal(
        guidance_levels(settings, first=5, last=14, every=3), levels[5:15:3]
    )
    low = guidance_levels(settings, max_level=10.0)
    np.testing.assert_array_equal(low, levels[levels <= 10.0])
    assert 0 < len(low) < len(levels)


class _Shift(eqx.Module):
    def __call__(self, x0):
        return x0 + 1.0


def test_guided_denoise_acts_only_at_its_levels():
    levels = jnp.array([10.0, 5.0])
    guided = GuidedDenoise(eqx.Partial(lambda x, s: 2 * x), _Shift(), levels)
    x = jnp.ones((3, 3))
    np.testing.assert_array_equal(guided(x, jnp.float32(5.0)), 3 * x)
    np.testing.assert_array_equal(guided(x, jnp.float32(7.0)), 2 * x)
    # Extra per-step conditioning args (used by jfold's StructureSampler) are forwarded.
    with_step = GuidedDenoise(eqx.Partial(lambda x, s, c: x + c), _Shift(), levels)
    np.testing.assert_array_equal(
        with_step(x, jnp.float32(5.0), jnp.float32(4.0)), 6 * x
    )
    np.testing.assert_array_equal(
        with_step(x, jnp.float32(7.0), jnp.float32(4.0)), 5 * x
    )


def test_guide_sampler_wraps_denoise_and_stops_grad_only_when_active():
    settings = SamplerSettings(sigmas=np.geomspace(160.0, 4e-4, 9).astype(np.float32))
    base = StructureSampler(eqx.Partial(lambda x, s: 2 * x), jnp.ones(5), settings)
    sampler = guide_sampler(base, _Shift(), max_level=10.0)
    assert isinstance(sampler.denoise, GuidedDenoise)
    x = jnp.ones((5, 3))
    active_sigma = sampler.denoise.levels[0]
    inactive_sigma = jnp.float32(100.0)
    np.testing.assert_array_equal(sampler.denoise(x, active_sigma), 2 * x + 1)
    np.testing.assert_array_equal(sampler.denoise(x, inactive_sigma), 2 * x)
    # Gradients are stopped on active guided steps, preserved on inactive steps.
    grad_active = jax.grad(lambda z: sampler.denoise(z, active_sigma).sum())(x)
    grad_inactive = jax.grad(lambda z: sampler.denoise(z, inactive_sigma).sum())(x)
    np.testing.assert_array_equal(grad_active, jnp.zeros_like(x))
    np.testing.assert_array_equal(grad_inactive, jnp.full_like(x, 2.0))


@pytest.mark.parametrize(
    "backend",
    [
        "opendde",
        "protenix",
        "mol1",
        "boltz2",
        "openfold3",
        "esmfold2",
        "promera",
        "bioemu2",
        "atlasfold",
    ],
)
def test_epitope_guide_supports_all_diffusion_backends(backend):
    """`epitope_guide(model.atoms(features), ...)` works across every diffusion backend."""
    from jfold.featurize import Chain, System
    from jfold.featurize.views import esmfold2 as esm_view

    from mosaic.models import (
        atlasfold,
        bioemu2,
        boltz2,
        esmfold2,
        mol1,
        opendde,
        openfold3,
        promera,
        protenix,
    )
    from mosaic.structure_prediction import TargetChain

    key = jax.random.key(0)
    chains = [TargetChain("ACDEF", use_msa=False), TargetChain("MKTAY", use_msa=False)]
    if backend == "opendde":
        model = object.__new__(opendde.OpenDDE)
        features = opendde.target_only_features(chains, architecture="opendde_v2", key=key)
    elif backend == "protenix":
        model = object.__new__(protenix.Protenix)
        features = protenix.featurize(chains, key=key)
    elif backend == "mol1":
        model = object.__new__(mol1.Mol1)
        features = mol1.feature_pack(mol1.featurize(mol1.mol1_system(chains), key=key))
    elif backend == "boltz2":
        model = object.__new__(boltz2.Boltz2)
        features = boltz2.target_only_features(chains, key=key)
    elif backend == "openfold3":
        model = object.__new__(openfold3.OpenFold3)
        features = openfold3.target_only_features(chains, key=key)
    elif backend == "esmfold2":
        model = object.__new__(esmfold2.ESMFold2)
        raw = esm_view.features(System((Chain("A", "ACDEF"), Chain("B", "MKTAY"))))
        features = esmfold2.ESMFold2Features(
            features=jax.tree.map(jnp.asarray, raw),
            atom37_slot=jnp.asarray(esmfold2.atom37_slots(raw)),
        )
    elif backend == "promera":
        model = object.__new__(promera.Promera)
        features = promera.view_features(chains, key=key)
    elif backend == "bioemu2":
        model = object.__new__(bioemu2.BioEmu2)
        features = bioemu2.featurize(chains, mode="structure")
    elif backend == "atlasfold":
        model = object.__new__(atlasfold.AtlasFold)
        features = atlasfold.target_only_features(chains)
    else:
        raise AssertionError(backend)

    info = model.atoms(features)
    g = epitope_guide(
        info,
        moving_tokens=np.arange(5),
        paratope_tokens=[1, 2, 3],
        epitope_tokens=[6, 7, 8],
    )
    assert len(g.moving) + len(g.fixed) == int(info.mask.sum())
    # Both chains contain C (1.7), N (1.6), O (1.55), and S (1.8: Cys in A, Met in B).
    np.testing.assert_allclose(np.unique(g.ra), [1.55, 1.6, 1.7, 1.8], atol=1e-6)
    np.testing.assert_allclose(np.unique(g.rb), [1.55, 1.6, 1.7, 1.8], atol=1e-6)
    assert g.groups.shape[0] == 3


@pytest.mark.parametrize("backend", ["opendde", "protenix", "atlasfold"])
def test_atoms_and_guide_after_set_sequence(backend):
    """After `set_sequence`, `model.atoms` reflects rebuilt binder atoms and masks."""
    from mosaic.common import TOKENS
    from mosaic.models import atlasfold, opendde, protenix
    from mosaic.structure_prediction import TargetChain

    key = jax.random.key(0)
    binder_seq = "ACDEF"
    pssm = jax.nn.one_hot(jnp.array([TOKENS.index(c) for c in binder_seq]), 20)
    target = [TargetChain("MKTAY", use_msa=False)]

    if backend == "opendde":
        model = object.__new__(opendde.OpenDDE)
        pack = opendde.binder_features(5, target, architecture="opendde_v2", key=key)
        updated = model.set_sequence(pack, pssm, key=jax.random.key(1))
        binder_atoms = pack.binder_atoms
    elif backend == "protenix":
        model = object.__new__(protenix.Protenix)
        raw = protenix.featurize([TargetChain("W" * 5, use_msa=False), *target], key=key)
        pack = protenix.Protenix.design_pack(raw, 5)
        updated = model.set_sequence(pack, pssm, key=jax.random.key(1))
        binder_atoms = pack.binder_atom_alloc
    elif backend == "atlasfold":
        model = object.__new__(atlasfold.AtlasFold)
        pack = model.binder_features(5, target, key=key)
        updated = model.set_sequence(pack, pssm, key=jax.random.key(1))
        binder_atoms = 5 * 14
    else:
        raise AssertionError(backend)

    info = model.atoms(updated)
    assert not info.mask.all()  # padding / empty slots are masked out
    # Host-side guide and jit-side `from_atoms` agree on real atom counts and elements.
    g_host = epitope_guide(
        info,
        moving_tokens=np.arange(5),
        paratope_tokens=[1, 2, 3],
        epitope_tokens=[6, 7, 8],
    )
    g_jit = eqx.filter_jit(
        lambda a: EpitopeGuide.from_atoms(
            a,
            binder_length=5,
            binder_atoms=binder_atoms,
            paratope_tokens=[1, 2, 3],
            epitope_tokens=[6, 7, 8],
            paratope_atoms=3 * 15,
        )
    )(info)
    assert len(g_host.moving) == int(g_jit.moving_mask.sum())
    assert len(g_host.fixed) == int(g_jit.fixed_mask.sum())
    assert len(g_host.paratope) == int(g_jit.paratope_mask.sum())
    np.testing.assert_allclose(np.unique(g_host.ra), [1.55, 1.6, 1.7, 1.8], atol=1e-6)
    np.testing.assert_allclose(np.unique(g_host.rb), [1.55, 1.6, 1.7, 1.8], atol=1e-6)
