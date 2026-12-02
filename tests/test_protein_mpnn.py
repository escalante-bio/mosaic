"""Test `inverse_fold`'s sampling with fixed residues and a decoding order."""

import types
from pathlib import Path

import gemmi
import jax
import jax.numpy as jnp
import numpy as np

from mosaic.common import TOKENS
from mosaic.losses.protein_mpnn import inverse_fold, load_chain
from mosaic.proteinmpnn.mpnn import load_mpnn_sol

# Ubiquitin's first 20 residues stand in for a binder, the rest for a target.
BINDER = 20
DESIGNED = np.arange(15, 20)


def _complex():
    st = gemmi.read_structure(str(Path(__file__).parent / "data" / "1ubq.cif"))
    st.remove_ligands_and_waters()
    sequence, coords = load_chain(st[0][0])
    asym_id = (np.arange(len(sequence)) >= BINDER).astype(np.int32)
    output = types.SimpleNamespace(
        backbone_coordinates=jnp.asarray(coords, jnp.float32),
        full_sequence=jax.nn.one_hot(
            jnp.array([TOKENS.index(c) for c in sequence]), 20
        ),
        asym_id=jnp.asarray(asym_id),
        residue_idx=jnp.asarray(
            np.where(
                asym_id == 0,
                np.arange(len(sequence)),
                np.arange(len(sequence)) - BINDER,
            )
        ),
    )
    return sequence, output


def test_pinned_residues_and_convergence():
    """Check that biased residues keep their identity and that one Jacobi iteration per
    designed residue, plus one, reaches the autoregressive sample."""
    sequence, output = _complex()
    native = jnp.array([TOKENS.index(c) for c in sequence[:BINDER]])
    free = jnp.zeros(BINDER, bool).at[DESIGNED].set(True)
    bias = jnp.where(free[:, None], 0.0, (jax.nn.one_hot(native, 20) - 1) * 1e9)
    key = jax.random.key(0)
    order = jax.random.uniform(key, (len(sequence),)).at[DESIGNED].add(2.0)
    mpnn = load_mpnn_sol()

    def sample(iterations):
        return inverse_fold(
            mpnn,
            BINDER,
            output,
            temp=0.1,
            key=key,
            jacobi_iterations=iterations,
            bias=bias,
            decoding_order=order,
        )

    exact = sample(len(DESIGNED) + 1)
    np.testing.assert_array_equal(exact[~free], native[~free])
    np.testing.assert_array_equal(sample(4 * len(DESIGNED)), exact)
