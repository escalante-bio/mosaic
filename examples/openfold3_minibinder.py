import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.90"

    import jax
    import jax.numpy as jnp
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    import mosaic.losses.structure_prediction as sp
    from mosaic.common import TOKENS
    from mosaic.losses.protein_mpnn import InverseFoldingSequenceRecovery
    from mosaic.models.openfold3 import OpenFold3
    from mosaic.notebook_utils import pdb_viewer
    from mosaic.optimizers import simplex_APGM
    from mosaic.proteinmpnn.mpnn import load_mpnn_sol
    from mosaic.structure_prediction import TargetChain

    return (
        InverseFoldingSequenceRecovery,
        OpenFold3,
        TOKENS,
        TargetChain,
        jax,
        jnp,
        load_mpnn_sol,
        mo,
        np,
        pdb_viewer,
        plt,
        simplex_APGM,
        sp,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # De novo minibinder design against IL-7Rα with OpenFold3
    """)
    return


@app.cell
def _(mo):
    mo.callout("First JIT compile of OpenFold3 can take several minutes.", kind="warn")
    return


@app.cell
def _(OpenFold3):
    model = OpenFold3()
    return (model,)


@app.cell
def _():
    # Human IL-7Rα extracellular domain (198 aa).
    TARGET_SEQUENCE = (
        "ELDDYSFSCYSQLEVNGSQHSLTCAFEDPDVNITNLEFEICGALVEVKCLNFRKL"
        "QEIYFIETKKFLLIGKSNICVKVGEKSLTCKKIDLTTIVKPEAPFDLSVVYREGA"
        "NDFVVTFNTSHLQKKYVKVLMHDVAYRQEKDENKWTHVNLSSTKLTLLQRKLQPA"
        "AMYEIKVRSIPDHYFKGFWSEWSPSYYFRTPEI"
    )

    BINDER_LENGTH = 90
    return BINDER_LENGTH, TARGET_SEQUENCE


@app.cell
def _(BINDER_LENGTH, TARGET_SEQUENCE, TargetChain, jax, model):
    # use_msa=False keeps the notebook offline.
    design_features = model.binder_features(
        binder_length=BINDER_LENGTH,
        chains=[TargetChain(TARGET_SEQUENCE, use_msa=False)],
        key=jax.random.key(0),
    )
    return (design_features,)


@app.cell
def _(InverseFoldingSequenceRecovery, jnp, load_mpnn_sol, sp):
    mpnn = load_mpnn_sol()

    structure_loss = (
        1.0 * sp.BinderTargetContact()
        + 1.0 * sp.WithinBinderContact()
        + 0.05 * sp.TargetBinderPAE()
        + 0.05 * sp.BinderTargetPAE()
        + 0.025 * sp.IPTMLoss()
        + 0.4 * sp.WithinBinderPAE()
        + 0.025 * sp.pTMEnergy()
        + 0.1 * sp.PLDDTLoss()
        + 10.0 * InverseFoldingSequenceRecovery(mpnn, temp=jnp.array(0.001))
    )
    return (structure_loss,)


@app.cell
def _(design_features, model, structure_loss):
    # If memory is tight, use sampler(8) and num_samples=2.
    design_loss = model.build_loss(
        loss=structure_loss,
        features=design_features,
        recycling_steps=1,
        sampler=model.sampler(20),
        num_samples=4,
    )
    return (design_loss,)


@app.cell
def _(BINDER_LENGTH, design_loss, jax, np, simplex_APGM):
    x0 = jax.nn.softmax(
        0.5
        * jax.random.gumbel(
            key=jax.random.key(np.random.randint(1_000_000)),
            shape=(BINDER_LENGTH, 20),
        )
    )
    _, pssm = simplex_APGM(
        loss_function=design_loss,
        x=x0,
        n_steps=100,
        stepsize=0.15 * np.sqrt(BINDER_LENGTH),
        momentum=0.3,
        scale=1.0,
        max_gradient_norm=1.0,
    )
    return (pssm,)


@app.cell
def _(BINDER_LENGTH, TOKENS, design_loss, jnp, mo, np, pssm, simplex_APGM):
    pssm_sharper, _ = simplex_APGM(
        loss_function=design_loss,
        x=jnp.log(pssm + 1e-5),
        n_steps=25,
        stepsize=0.5 * np.sqrt(BINDER_LENGTH),
        momentum=0.0,
        scale=1.3,
        logspace=False,
        max_gradient_norm=1.0,
    )

    sequence = "".join(TOKENS[int(i)] for i in pssm_sharper.argmax(-1))
    mo.md(f"**Designed binder sequence ({BINDER_LENGTH} aa):** `{sequence}`")
    return (pssm_sharper,)


@app.cell
def _(mo, pssm_sharper, plt):
    _f = plt.imshow(pssm_sharper, aspect="auto")
    plt.xlabel("Amino acid")
    plt.ylabel("Binder position")
    plt.colorbar()
    _f
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Re-predict and inspect
    """)
    return


@app.cell
def _(design_features, jax, mo, model, pdb_viewer, pssm_sharper):
    prediction = model.predict(
        PSSM=pssm_sharper,
        features=design_features,
        recycling_steps=4,
        key=jax.random.key(0),
    )

    mo.vstack(
        [
            mo.md(f"**ipTM:** {float(prediction.iptm):.3f}"),
            pdb_viewer(prediction.st),
        ]
    )
    return (prediction,)


@app.cell
def _(BINDER_LENGTH, mo, np, plt, prediction):
    _pae = plt.imshow(prediction.pae)
    plt.title("PAE")
    plt.colorbar()

    _plddt = plt.figure(dpi=125)
    plt.plot(prediction.plddt)
    plt.title("pLDDT")
    plt.vlines(
        [BINDER_LENGTH],
        float(np.min(prediction.plddt)),
        float(np.max(prediction.plddt)),
        linestyle="dashed",
        color="red",
    )
    mo.ui.tabs({"PAE": _pae, "pLDDT": _plddt})
    return


@app.cell
def _(mo, prediction):
    mo.download(
        data=prediction.st.make_minimal_pdb(),
        filename="openfold3_il7ra_binder.pdb",
        label="Download designed complex (PDB)",
    )
    return


if __name__ == "__main__":
    app.run()
