import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Epitope-conditioned VHH CDR-H3 design with OpenDDE v2

    This recreates Case 1 of OpenDDE's design guide in mosaic:

    1. **Backbones.** OpenDDE v2 folds a VHH, whose CDR-H3 is ten masked residues (`X`), with
       its antigen. The model designs the H3 backbone, and a distance constraint asks for the
       VHH to lie within 8 Å of two epitope residues.
    2. **Sequences.** SolubleMPNN designs the H3 sequence on each backbone, with the rest of the
       complex fixed.
    3. **Screening.** OpenDDE refolds every design with the antigen, without the constraint. A
       design is a hit when the refold is confident (ipTM ≥ 0.8) and puts H3 where it was
       designed (H3 CA RMSD ≤ 2 Å after superposing the antigen).

    The OpenDDE v2 weights are under the
    [OpenDDE-v2 Community License](https://github.com/aurekaresearch/OpenDDE/blob/main/LICENSE-OpenDDE-v2.md),
    not Apache-2.0: running the model for outside parties needs a written agreement with Aureka.
    """)


@app.cell
def _():
    import os

    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

    import time
    import urllib.request

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from jfold.models import opendde as jfold_opendde

    from mosaic.common import TOKENS
    from mosaic.losses.protein_mpnn import inverse_fold
    from mosaic.models.opendde import DistanceConstraints, OpenDDE, SiteDistance
    from mosaic.notebook_utils import pdb_viewer
    from mosaic.proteinmpnn.mpnn import load_mpnn_sol
    from mosaic.structure_prediction import TargetChain

    return (
        DistanceConstraints,
        OpenDDE,
        SiteDistance,
        TOKENS,
        TargetChain,
        eqx,
        inverse_fold,
        jax,
        jfold_opendde,
        jnp,
        load_mpnn_sol,
        mo,
        np,
        pdb_viewer,
        plt,
        time,
        urllib,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Inputs

    The antigen and VHH are upstream's (PDB 7ST3), with the antigen's MSA from upstream's
    example files. Each `X` in the VHH is a masked CDR-H3 residue. The VHH is chain A and the
    antigen chain B throughout.
    """)


@app.cell
def _(urllib):
    ANTIGEN = (
        "YMLDLQPETTDLYCGGGGSGGGGSGGGGSIQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWS"
        "FYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDMGGGGSGGGGSGGGGSGGGGSGSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQ"
        "FVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGCYNQSEAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKD"
        "YIALKEDLRSWTAADMCAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTDAPKTHMTHHAVSDHEATLRCWALSFYPAE"
        "ITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWEHHHHHH"
    )
    VHH = (
        "EVKLVESGGGLVQPGGSLRLSCAASGSIFSINTMGWYRQTPGKQRDLVADISSGGSTKYGDSVKGRFTISRDNTKNTVYLQMNSLKPED"
        "TAVYYCXXXXXXXXXXWGQGTQVTVSS"
    )
    EPITOPE = (69, 72)  # antigen residue numbers, from 1
    MAX_DISTANCE = 8.0  # Å
    H3 = [i for i, c in enumerate(VHH) if c == "X"]  # positions in the VHH, from 0

    MSA_URL = "https://raw.githubusercontent.com/aurekaresearch/OpenDDE/main/examples/constraint/msa/7st3/1/"
    antigen_msa = "".join(
        urllib.request.urlopen(MSA_URL + name).read().decode()
        for name in ("pairing.a3m", "non_pairing.a3m")
    )
    return ANTIGEN, EPITOPE, H3, MAX_DISTANCE, VHH, antigen_msa


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## The models

    As upstream's design guide recommends, the design-optimized `v2_co` weights generate the
    backbones and the standard `v2` weights refold and rank the designs.
    `jfold.models.opendde.autocast` runs each trunk in bfloat16 with cuDNN flash triangle
    attention, as upstream's runner does under `torch.autocast`; diffusion and confidence stay
    in float32.
    """)


@app.cell
def _(OpenDDE, jax, jfold_opendde):
    # Flash attention needs cuDNN, so only on a GPU.
    _flash = jax.default_backend() == "gpu"
    design_model = OpenDDE(
        jfold_opendde.autocast(OpenDDE.v2_co().model, flash=_flash)
    )
    refold_model = OpenDDE(
        jfold_opendde.autocast(OpenDDE.v2().model, flash=_flash)
    )
    return design_model, refold_model


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1. Backbones

    As upstream's runner does, each seed runs the trunk once (ten passes, each with its own
    random 1280 MSA rows) and then draws five structures from it with upstream's 200-step
    sampler. The five share a trunk, so they are correlated; seeds are the independent unit.
    """)


@app.cell
def _():
    NUM_SEEDS = 4
    SAMPLES_PER_SEED = 5  # upstream's default for the backbones
    SAMPLES_PER_REFOLD = 1
    SEQUENCES_PER_BACKBONE = 1
    return (
        NUM_SEEDS,
        SAMPLES_PER_REFOLD,
        SAMPLES_PER_SEED,
        SEQUENCES_PER_BACKBONE,
    )


@app.cell
def _(eqx, jax):
    @eqx.filter_jit
    def run_trunk(model, features, sequence, key):
        """Set the binder `sequence` if given, then run the trunk."""
        k_prepare, k_trunk = jax.random.split(key)
        features, inputs = model.prepare(features, sequence, key=k_prepare)
        return model.run_trunk(
            features,
            inputs,
            recycling_steps=model.inference_recycling_steps,
            key=k_trunk,
        )

    @eqx.filter_jit
    def sample(model, trunk, key, num_samples):
        """Draw `num_samples` structures from `trunk`. Diffusion runs on all of them at once;
        the confidence head runs on one at a time, which bounds its memory."""
        sampler = model.structure_sampler(trunk, model.upstream_sampler())
        coords = jax.vmap(sampler.sample)(jax.random.split(key, num_samples))
        return jax.lax.map(lambda x: model.evaluate_structure(trunk, x), coords)

    def predict_seed(model, features, key, num_samples, sequence=None):
        """One trunk and `num_samples` structures from it, as upstream does per seed."""
        k_trunk, k_samples = jax.random.split(key)
        trunk = run_trunk(model, features, sequence, k_trunk)
        outputs = sample(model, trunk, k_samples, num_samples)
        return [
            jax.tree.map(lambda x: x[i], outputs) for i in range(num_samples)
        ]

    return (predict_seed,)


@app.cell
def _(
    ANTIGEN,
    DistanceConstraints,
    EPITOPE,
    MAX_DISTANCE,
    NUM_SEEDS,
    SAMPLES_PER_SEED,
    SiteDistance,
    TargetChain,
    VHH,
    antigen_msa,
    design_model,
    jax,
    mo,
    predict_seed,
    time,
):
    key = jax.random.key(0)
    constraints = DistanceConstraints(
        site=[SiteDistance(["A"], [("B", n) for n in EPITOPE], MAX_DISTANCE)]
    )
    complex_features = design_model.target_only_features(
        [
            TargetChain(VHH, use_msa=False),
            TargetChain(ANTIGEN, msa=antigen_msa),
        ],
        key=jax.random.fold_in(key, 0),
        constraints=constraints,
    )
    _start = time.time()
    backbones, backbone_seeds = [], []
    for _seed in mo.status.progress_bar(
        range(NUM_SEEDS), title="Backbones", subtitle="per seed"
    ):
        _samples = predict_seed(
            design_model,
            complex_features,
            jax.random.fold_in(key, 1 + _seed),
            SAMPLES_PER_SEED,
        )
        backbones += _samples
        backbone_seeds += [_seed] * len(_samples)
    backbone_seconds = time.time() - _start
    return backbone_seconds, backbone_seeds, backbones, key


@app.cell
def _(
    EPITOPE,
    H3,
    MAX_DISTANCE,
    NUM_SEEDS,
    VHH,
    backbone_seconds,
    backbone_seeds,
    backbones,
    mo,
    np,
):
    def ca(output):
        """CA coordinates of the VHH and of the antigen."""
        x = np.asarray(output.backbone_coordinates[:, 1])
        return x[: len(VHH)], x[len(VHH) :]

    def h3_to_epitope(output):
        """The largest distance from an epitope residue to its nearest H3 residue."""
        vhh, antigen = ca(output)
        epitope = antigen[[n - 1 for n in EPITOPE]]
        return float(
            np.linalg.norm(epitope[:, None] - vhh[H3][None], axis=-1)
            .min(1)
            .max()
        )

    _rows = [
        {
            "backbone": i,
            "seed": backbone_seeds[i],
            "H3 to epitope (Å)": h3_to_epitope(o),
            "H3 on epitope": h3_to_epitope(o) <= MAX_DISTANCE,
        }
        for i, o in enumerate(backbones)
    ]
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        len(backbones),
                        label="backbones",
                        caption=f"{NUM_SEEDS} seeds",
                    ),
                    mo.stat(
                        sum(r["H3 on epitope"] for r in _rows),
                        label="H3 on the epitope",
                        caption=f"within {MAX_DISTANCE:g} Å of each epitope residue",
                    ),
                    mo.stat(
                        f"{backbone_seconds:.0f} s",
                        label="time",
                        caption="with compilation",
                    ),
                ],
                justify="start",
            ),
            mo.ui.table(
                _rows,
                format_mapping={"H3 to epitope (Å)": "{:.1f}".format},
                selection=None,
                page_size=10,
            ),
        ]
    )
    return (ca,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2. Sequences

    `inverse_fold` samples from SolubleMPNN at temperature 0.1. A large bias pins the framework
    to its own residues, and the decoding order puts the antigen and framework first and H3
    last, in a random order, as LigandMPNN decodes fixed residues before designed ones. With
    the Gumbel noise fixed, each Jacobi iteration settles one more H3 residue in decoding
    order, so `len(H3) + 1` iterations give exactly the autoregressive sample.
    """)


@app.cell
def _(H3, TOKENS, VHH, eqx, inverse_fold, jax, jnp, load_mpnn_sol):
    mpnn = load_mpnn_sol()
    TEMPERATURE = 0.1
    _native = jnp.array([0 if c == "X" else TOKENS.index(c) for c in VHH])
    _free = jnp.zeros(len(VHH), bool).at[jnp.array(H3)].set(True)
    framework_bias = jnp.where(
        _free[:, None], 0.0, (jax.nn.one_hot(_native, 20) - 1) * 1e9
    )

    @eqx.filter_jit
    def design_h3(mpnn, output, bias, key):
        """Sample H3 on the backbone `output`, keeping the framework, and return the VHH."""
        k_order, k_sample = jax.random.split(key)
        order = (
            jax.random.uniform(k_order, output.asym_id.shape)
            .at[jnp.array(H3)]
            .add(2.0)
        )
        return inverse_fold(
            mpnn,
            len(VHH),
            output,
            temp=TEMPERATURE,
            key=k_sample,
            jacobi_iterations=len(H3) + 1,
            bias=bias,
            decoding_order=order,
        )

    return design_h3, framework_bias, mpnn


@app.cell
def _(
    H3,
    SEQUENCES_PER_BACKBONE,
    TOKENS,
    VHH,
    backbones,
    design_h3,
    framework_bias,
    jax,
    key,
    mo,
    mpnn,
):
    designs = []
    for _i, _output in enumerate(backbones):
        for _j in range(SEQUENCES_PER_BACKBONE):
            _key = jax.random.fold_in(jax.random.fold_in(key, 1000 + _i), _j)
            _vhh = "".join(
                TOKENS[int(a)]
                for a in design_h3(mpnn, _output, framework_bias, _key)
            )
            assert all(a == b for a, b in zip(_vhh, VHH) if b != "X")
            designs.append(
                {
                    "backbone": _i,
                    "vhh": _vhh,
                    "H3": "".join(_vhh[i] for i in H3),
                }
            )
    mo.ui.table(
        [
            {"design": i, "backbone": d["backbone"], "H3": d["H3"]}
            for i, d in enumerate(designs)
        ],
        selection=None,
        page_size=10,
    )
    return (designs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. Screening

    The VHH is featurized once as a design binder, chain A, with the antigen as chain B and no
    constraint. For each design, the trunk sets the binder's sequence and rebuilds its atoms
    (repacks it) inside the compiled function, so every refold after the first reuses one
    compilation. Each design gets one trunk and `SAMPLES_PER_REFOLD` samples, and the most
    confident sample by ipTM is scored.
    """)


@app.cell
def _(
    ANTIGEN,
    SAMPLES_PER_REFOLD,
    TOKENS,
    TargetChain,
    VHH,
    antigen_msa,
    designs,
    jax,
    jnp,
    key,
    mo,
    predict_seed,
    refold_model,
    time,
):
    binder_features = refold_model.binder_features(
        len(VHH),
        [TargetChain(ANTIGEN, msa=antigen_msa)],
        key=jax.random.fold_in(key, 2000),
    )
    refolds = []
    _start = time.time()
    for _i, _d in enumerate(
        mo.status.progress_bar(designs, title="Refolds", subtitle="per design")
    ):
        _pssm = jax.nn.one_hot(
            jnp.array([TOKENS.index(c) for c in _d["vhh"]]), 20
        )
        _samples = predict_seed(
            refold_model,
            binder_features,
            jax.random.fold_in(key, 3000 + _i),
            SAMPLES_PER_REFOLD,
            sequence=_pssm,
        )
        refolds.append(max(_samples, key=lambda o: float(o.iptm(len(VHH)))))
    refold_seconds = time.time() - _start
    return refold_seconds, refolds


@app.cell
def _(H3, VHH, backbones, ca, designs, np, refolds):
    def kabsch(mobile, target):
        """The rotation and translation that best superpose `mobile` onto `target`."""
        mc, tc = mobile.mean(0), target.mean(0)
        u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
        d = np.sign(np.linalg.det(u @ vt))
        rotation = u @ np.diag([1, 1, d]) @ vt
        return rotation, tc - mc @ rotation

    def h3_rmsd(backbone, refold):
        """H3 CA RMSD between a design backbone and its refold, after superposing the antigens."""
        (vhh_a, antigen_a), (vhh_b, antigen_b) = ca(backbone), ca(refold)
        rotation, shift = kabsch(antigen_b, antigen_a)
        moved = vhh_b[H3] @ rotation + shift
        return float(np.sqrt(((moved - vhh_a[H3]) ** 2).sum(-1).mean()))

    results = []
    for _i, (_d, _r) in enumerate(zip(designs, refolds)):
        _iptm, _rmsd = (
            float(_r.iptm(len(VHH))),
            h3_rmsd(backbones[_d["backbone"]], _r),
        )
        results.append(
            {
                "design": _i,
                "backbone": _d["backbone"],
                "H3": _d["H3"],
                "ipTM": _iptm,
                "H3 RMSD (Å)": _rmsd,
                "hit": _iptm >= 0.8 and _rmsd <= 2.0,
            }
        )
    results.sort(key=lambda r: -r["ipTM"])
    return (results,)


@app.cell
def _(mo, plt, refold_seconds, results):
    _hits = [r for r in results if r["hit"]]
    _fig, _ax = plt.subplots(figsize=(5, 3.5))
    _ax.scatter(
        [r["H3 RMSD (Å)"] for r in results],
        [r["ipTM"] for r in results],
        c=["tab:green" if r["hit"] else "tab:gray" for r in results],
        s=18,
    )
    _ax.axhline(0.8, color="k", lw=0.8, ls="--")
    _ax.axvline(2.0, color="k", lw=0.8, ls="--")
    _ax.set_xlabel("H3 CA RMSD to the design backbone (Å)")
    _ax.set_ylabel("refold ipTM")
    _ax.set_ylim(0, 1)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(len(results), label="designs"),
                    mo.stat(
                        len(_hits),
                        label="hits",
                        caption=f"{len(_hits) / len(results):.0%} of designs",
                    ),
                    mo.stat(
                        f"{refold_seconds:.0f} s",
                        label="refold time",
                        caption="with compilation",
                    ),
                ],
                justify="start",
            ),
            mo.hstack(
                [
                    mo.as_html(_fig),
                    mo.ui.table(
                        results,
                        format_mapping={
                            "ipTM": "{:.2f}".format,
                            "H3 RMSD (Å)": "{:.2f}".format,
                        },
                        selection=None,
                        page_size=10,
                    ),
                ],
                widths=[2, 3],
            ),
        ]
    )


@app.cell
def _(mo, pdb_viewer, refolds, results):
    # The most confident refold: the designed VHH is chain A, the antigen chain B.
    _best = results[0]
    mo.vstack(
        [
            mo.md(
                f"**Design {_best['design']}**, H3 `{_best['H3']}`: ipTM {_best['ipTM']:.2f}, "
                f"H3 RMSD {_best['H3 RMSD (Å)']:.2f} Å"
            ),
            pdb_viewer(refolds[_best["design"]].to_structure()),
        ]
    )


if __name__ == "__main__":
    app.run()
