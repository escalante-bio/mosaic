"""Test `OpenDDE` with jfold's featurization and forward pass."""

import types

import gemmi
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jfold.featurize.system import THREE_LETTER
from jfold.featurize.views import opendde as view
from jfold.models import opendde as jfold_opendde
from jfold_testing import atom_positions

from mosaic.common import TOKENS
from mosaic.models import opendde
from mosaic.models.jfold_featurize import jfold_system
from mosaic.models.opendde import OpenDDE
from mosaic.structure_prediction import ATOM37_NAMES, PolymerType, TargetChain

TARGET = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKAL"
BINDER_LENGTH = 12


@pytest.mark.parametrize(
    "chain",
    [
        TargetChain("ACGT", polymer_type=PolymerType.DNA, use_msa=False),
        TargetChain("ACDZ", use_msa=False),
        TargetChain("ACDE", use_msa=False, template_chain=gemmi.Chain("A")),
    ],
)
def test_unsupported_chains_raise(chain):
    key = jax.random.key(0)
    with pytest.raises(NotImplementedError, match="OpenDDE on jfold"):
        opendde.target_only_features([chain], architecture="opendde_v2", key=key)
    with pytest.raises(NotImplementedError, match="OpenDDE on jfold"):
        opendde.binder_features(4, [chain], architecture="opendde_v2", key=key)


def _onehot(sequence: str):
    return jax.nn.one_hot(jnp.array([TOKENS.index(c) for c in sequence]), 20)


def _assert_same_conformers(ours, ref, atom_to_token):
    """Check that each residue's reference conformer is the same up to its pose."""
    ours, ref = np.asarray(ours, np.float64), np.asarray(ref, np.float64)
    for t in np.unique(atom_to_token):
        a, b = ours[atom_to_token == t], ref[atom_to_token == t]
        np.testing.assert_allclose(
            np.linalg.norm(a[:, None] - a[None], axis=-1),
            np.linalg.norm(b[:, None] - b[None], axis=-1),
            atol=1e-4,
        )


@pytest.mark.parametrize("binder", ["ACDEFHIKLMNP", "QRSTVWYAGCGG"])
def test_rebuilt_binder_is_the_designed_sequence(binder):
    """Check that `set_sequence` gives the view's features of the designed sequence."""
    target = [
        TargetChain("MKTAYIAKQRG", use_msa=False),
        TargetChain("ACDW", use_msa=False),
    ]
    design = opendde.binder_features(
        len(binder), target, architecture="opendde_v2", key=jax.random.key(0)
    )
    pssm = _onehot(binder)
    ours = opendde.set_binder_sequence(design, pssm, jax.random.key(1)).features
    ref = opendde.target_only_features(
        [TargetChain(binder, use_msa=False), *target],
        architecture="opendde_v2",
        key=jax.random.key(2),
    )
    num_atoms = ref["ref_pos"].shape[0]
    assert int(ours["atom_pad_mask"].sum()) == num_atoms
    assert not ours["atom_pad_mask"][num_atoms:].any()
    real = {
        k: v[:num_atoms] if v.shape[0] == ours["ref_pos"].shape[0] else v
        for k, v in ours.items()
    }
    skip = {"ref_pos"}
    if "G" in binder:
        skip |= {"atom_to_structural_token_idx"}
        skip |= {k for k in view.STRUCTURAL_KEYS if real[k].shape != ref[k].shape}
    for k, v in ref.items():
        if k not in skip:
            np.testing.assert_array_equal(real[k], v, err_msg=k)
    _assert_same_conformers(real["ref_pos"], ref["ref_pos"], ref["atom_to_token_idx"])


def _constraints():
    """A site on target residues 5-7 near the binder, chain A, and a pair bound between the
    binder's first residue and target residue 10."""
    return opendde.DistanceConstraints(
        pair=[opendde.PairDistance([("A", 1)], [("B", 10)], 12.0)],
        site=[opendde.SiteDistance(["A"], [("B", n) for n in (5, 6, 7)], 8.0)],
    )


def test_constraints_reach_the_model():
    """Check that a design's distance constraints are the view's, survive `set_sequence`
    and become the model's pair features."""
    target = [TargetChain("MKTAYIAKQRG", use_msa=False)]
    design = opendde.binder_features(
        4,
        target,
        architecture="opendde_v2",
        key=jax.random.key(0),
        constraints=_constraints(),
    )
    system = jfold_system([TargetChain("WWWW", use_msa=False), *target])
    expected = view.distance_constraint(system, _constraints())
    assert expected[..., 0].sum() == 2 and expected[..., 3].sum() == 12
    designed = opendde.set_binder_sequence(design, _onehot("ACDE"), jax.random.key(1))
    np.testing.assert_array_equal(designed.features["distance_constraint"], expected)
    pair = jfold_opendde.features(designed.features).pair_features
    np.testing.assert_array_equal(pair, expected)
    assert (
        "distance_constraint"
        not in opendde.binder_features(
            4, target, architecture="opendde_v2", key=jax.random.key(0)
        ).features
    )


def test_v1_refuses_constraints():
    v1 = OpenDDE(types.SimpleNamespace(trunk_init=None))
    target = [TargetChain("MKTAYIAKQRG", use_msa=False)]
    with pytest.raises(ValueError, match="only OpenDDE v2"):
        v1.binder_features(4, target, key=jax.random.key(0), constraints=_constraints())
    with pytest.raises(ValueError, match="only OpenDDE v2"):
        v1.target_only_features(
            target, key=jax.random.key(0), constraints=_constraints()
        )


def _check_placement(placed, original):
    """Check that `placed` moves each real residue's conformer rigidly to a centroid within
    1 Å of the origin along each axis, and leaves padding atoms where they were."""
    uid = np.asarray(original["ref_space_uid"])
    real = uid < original["restype"].shape[0]
    _assert_same_conformers(
        np.asarray(placed["ref_pos"])[real],
        np.asarray(original["ref_pos"])[real],
        uid[real],
    )
    for t in np.unique(uid[real]):
        centre = np.asarray(placed["ref_pos"])[uid == t].mean(0)
        assert np.all(np.abs(centre) <= 1.0 + 1e-4), (t, centre)
    np.testing.assert_array_equal(
        np.asarray(placed["ref_pos"])[~real], np.asarray(original["ref_pos"])[~real]
    )


def test_place_conformers():
    target = [
        TargetChain("MKTAYIAKQRG", use_msa=False),
        TargetChain("ACDW", use_msa=False),
    ]
    features = opendde.target_only_features(
        target, architecture="opendde_v2", key=jax.random.key(0)
    )
    a = opendde.place_conformers(features, jax.random.key(1))
    b = opendde.place_conformers(features, jax.random.key(2))
    _check_placement(a, features)
    _check_placement(b, features)
    # `segment_sum` on GPU uses atomic float adds, which can vary by 1-2 ULPs across calls.
    np.testing.assert_allclose(
        a["ref_pos"],
        opendde.place_conformers(features, jax.random.key(1))["ref_pos"],
        atol=1e-6,
    )
    assert (
        np.abs(np.asarray(a["ref_pos"]) - np.asarray(b["ref_pos"])).min(-1).max() > 0.1
    )
    assert {k for k in features if not np.array_equal(a[k], features[k])} == {"ref_pos"}
    # A shorter binder sequence leaves padding atoms, which must not move.
    design = opendde.binder_features(
        4, target, architecture="opendde_v2", key=jax.random.key(0)
    )
    designed = opendde.set_binder_sequence(design, _onehot("ACDG"), jax.random.key(3))
    assert not designed.features["atom_pad_mask"].all()
    _check_placement(
        opendde.place_conformers(designed.features, jax.random.key(4)),
        designed.features,
    )


class _NoEmbed(OpenDDE):
    """OpenDDE without weights, whose `embed` returns nothing, to test `prepare`."""

    def embed(self, features, *, key):
        return None


def test_prepare_places_conformers_per_key():
    """Check that `prepare` places the conformers anew from its key, for target-only and
    design features, and changes nothing else."""
    model = _NoEmbed(types.SimpleNamespace())
    target = [TargetChain("MKTAYIAKQRG", use_msa=False)]
    features = opendde.target_only_features(
        target, architecture="opendde_v2", key=jax.random.key(0)
    )
    a, _ = model.prepare(features, None, key=jax.random.key(1))
    b, _ = model.prepare(features, None, key=jax.random.key(2))
    again, _ = model.prepare(features, None, key=jax.random.key(1))
    np.testing.assert_allclose(a["ref_pos"], again["ref_pos"], atol=1e-6)
    assert not np.allclose(a["ref_pos"], b["ref_pos"])
    _check_placement(a, features)
    assert {k for k in features if not np.array_equal(a[k], features[k])} == {"ref_pos"}

    design = opendde.binder_features(
        4, target, architecture="opendde_v2", key=jax.random.key(0)
    )
    designed, _ = model.prepare(design, _onehot("ACDE"), key=jax.random.key(1))
    other, _ = model.prepare(design, _onehot("ACDE"), key=jax.random.key(2))
    # The conformers' shapes and the padding do not depend on the rebuild's key.
    rebuilt = opendde.set_binder_sequence(design, _onehot("ACDE"), jax.random.key(9))
    _check_placement(designed.features, rebuilt.features)
    target_atoms = np.asarray(designed.features["atom_to_token_idx"]) >= 4
    assert not np.allclose(
        np.asarray(designed.features["ref_pos"])[target_atoms],
        np.asarray(other.features["ref_pos"])[target_atoms],
    )


def test_x_is_a_masked_backbone():
    """Check that an X in a target keeps only its backbone atoms, as upstream's masked
    design does."""
    features = opendde.target_only_features(
        [TargetChain("MKXAY", use_msa=False)],
        architecture="opendde_v2",
        key=jax.random.key(0),
    )
    atoms = np.flatnonzero(features["atom_to_token_idx"] == 2)
    names = [
        "".join(chr(c + 32) for c in n).strip()
        for n in features["ref_atom_name_chars"][atoms].argmax(-1)
    ]
    assert names == ["N", "CA", "C", "O"]


@pytest.fixture(scope="module")
def model():
    return OpenDDE.v1()


def _assert_sensible(prediction, target_start: int):
    """Check that a prediction is sensible and written where it places the atoms."""
    output = prediction.model_output
    assert jnp.isfinite(output.structure_coordinates).all()
    assert ((output.plddt >= 0) & (output.plddt <= 1)).all()
    ca = output.backbone_coordinates[target_start:, 1]
    gaps = jnp.linalg.norm(ca[1:] - ca[:-1], axis=-1)
    assert 3.0 < float(jnp.median(gaps)) < 4.5
    assert np.isfinite(atom_positions(prediction.st)).all()


@pytest.mark.slow
@pytest.mark.model_forward
def test_target_only(model):
    """Check a target-only prediction with an MSA."""
    chains = [TargetChain(sequence=TARGET, use_msa=True)]
    features = model.target_only_features(chains, key=jax.random.key(5))

    coords = features["ref_pos"]
    atoms = model.atom37(features, coords)
    (chain,) = model.structure(features, coords)[0]
    assert (chain.name, chain[0].seqid.num) == ("A", 1)
    assert gemmi.one_letter_code([r.name for r in chain]) == TARGET
    assert len(chain) == len(TARGET)
    for residue, mask, positions in zip(chain, atoms.mask, atoms.coords, strict=True):
        written = {a.name: a.pos.tolist() for a in residue}
        assert set(written) == {ATOM37_NAMES[i] for i in np.flatnonzero(mask)}
        for name, position in written.items():
            np.testing.assert_allclose(
                position, positions[ATOM37_NAMES.index(name)], atol=1e-3
            )

    prediction = model.predict(features=features, key=jax.random.key(4))
    _assert_sensible(prediction, 0)


@pytest.mark.slow
@pytest.mark.model_forward
@pytest.mark.parametrize("gly", [False, True])
def test_design_prediction(model, gly):
    """Check that a design set to a soft PSSM predicts a sensible structure and iPTM."""
    chains = [TargetChain(sequence=TARGET, use_msa=False)]
    features = model.binder_features(BINDER_LENGTH, chains, key=jax.random.key(5))
    logits = 2.0 * jax.random.normal(jax.random.key(1), (BINDER_LENGTH, 20))
    if gly:
        pssm = jax.nn.softmax(logits).at[3].set(jax.nn.one_hot(TOKENS.index("G"), 20))
    else:
        pssm = jax.nn.softmax(logits.at[:, TOKENS.index("W")].add(20.0))
    prediction = model.predict(
        PSSM=pssm,
        features=features,
        key=jax.random.key(4),
    )
    _assert_sensible(prediction, BINDER_LENGTH)
    assert 0 <= float(prediction.iptm) <= 1
    names = [THREE_LETTER[TOKENS[k]] for k in np.asarray(pssm).argmax(-1)]
    assert [r.name for r in prediction.st[0][0]] == names


@pytest.mark.slow
@pytest.mark.model_forward
def test_samplers(model):
    """Check upstream's 200-step sampler and recycling counts."""
    sampler = model.upstream_sampler()
    assert len(sampler.sigmas) == 201
    assert (np.diff(sampler.sigmas) < 0).all()
    assert sampler.center.__name__ == "masked_centering"
    assert sampler.align.__name__ == "no_alignment"
    assert (model.design_recycling_steps, model.inference_recycling_steps) == (4, 10)


@pytest.mark.slow
def test_v1_featurizes_v1_templates(model):
    """Check that v1 gets OpenDDE 1.0's empty templates, which its weights were trained
    with, not 2.0's."""
    assert model.architecture == "opendde_v1"
    chains = [TargetChain(sequence=TARGET, use_msa=False)]
    target = model.target_only_features(chains, key=jax.random.key(0))
    design = model.binder_features(4, chains, key=jax.random.key(0)).features
    for features in (target, design):
        np.testing.assert_array_equal(
            features["template_aatype"][:, 0], view.TEMPLATE_AATYPE["opendde_v1"]
        )


@pytest.mark.slow
@pytest.mark.model_forward
def test_constrained_design_prediction():
    """Check that OpenDDE v2 predicts a sensible structure for a constrained design."""
    model = OpenDDE.v2()
    chains = [TargetChain(sequence=TARGET, use_msa=False)]
    features = model.binder_features(
        BINDER_LENGTH, chains, key=jax.random.key(5), constraints=_constraints()
    )
    pssm = jax.nn.softmax(
        2.0 * jax.random.normal(jax.random.key(1), (BINDER_LENGTH, 20))
    )
    prediction = model.predict(PSSM=pssm, features=features, key=jax.random.key(4))
    _assert_sensible(prediction, BINDER_LENGTH)
    assert 0 <= float(prediction.iptm) <= 1
