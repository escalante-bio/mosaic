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
