# ========================================================================================
#  (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
#  This program was produced under U.S. Government contract 89233218CNA000001 for Los
#  Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
#  for the U.S. Department of Energy/National Nuclear Security Administration. All rights
#  in the program are reserved by Triad National Security, LLC, and the U.S. Department
#  of Energy/National Nuclear Security Administration. The Government is granted for
#  itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
#  license in this material to reproduce, prepare derivative works, distribute copies to
#  the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
# This file was made in part with generative AI.

#
# Regression test for the tensor diffusivity of the braginskii resistivity model: the
# implicit decay of a Fourier mode across a strong uniform field B0 (Hall parameter about
# 3, D_perp / D_par about 1.4) in fully ionized hydrogen. On the uniform grid with
# uniform coefficients the mode is an eigenvector of the discrete operator, with rate
#   (D_par + f (D_perp - D_par)) lam,  lam = sum_d (sin(k_d dx / 2) / (dx / 2))^2,
# where f = 0 for a current along B0 and, for one across it, the square of the factor
# c = cos(pi dx) by which averaging the edge currents to the cells and the cell EMF back
# to the edges damps the mode, per direction of the averaging: f = c^2 for a current in
# the plane (edges along x and y, each averaged along one direction) and c^4 for one
# along z (edges at the nodes). The decay of the mode is checked against the backward
# Euler decay at this rate, with D_par and D_perp from the output, for each case: bhat0
# along z and along the diagonal (1, -1, 0) / sqrt(2), which exercises the off-diagonal
# coefficients, and the current along and across it. The rate across the field is also
# checked to converge to the continuum D_perp k^2 at second order. Every run checks that
# div B and the total and ion energies are unchanged to round-off, with the Ohmic heating
# in the electrons. A weak-field run, where the Hall parameter is 1e-10 and the
# anisotropic part vanishes, must reproduce the Spitzer model with eta = alpha_par(Z = 1)
# to round-off. The solver iterations are bounded at two resolutions and at large dt,
# also with a broad spectrum of modes, and an explicit run checks the energy and div B.
# Only meaningful in a UniformCartesian build; skipped otherwise.

# Modules
import logging
import os
import sys
import numpy as np
import scripts.utils.riot as riot

sys.path.insert(
    0,
    "../external/parthenon/scripts/python/packages/parthenon_tools/parthenon_tools",
)
from phdf import phdf

sys.path[:0] = [riot.riot_input_path, riot.singularity_path, "../inputs/mhd"]
from resistive_aniso import DIRECTIONS, mode_shape

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
# alpha_par of Z = 1 (Davies et al. 2021), the braginskii D_par / Spitzer D
ALPHA_PAR = 0.506660088801
# (problem_id, generator arguments, the power of cos(pi dx) in f, "par" for a current
# along B0 (f = 0), or None for no rate check)
# Two steps, D_perp dt / dx^2 = 5 (32^2) and 19 (64^2)
STIFF = ["--nsteps", "2"]
RUNS = [
    ("resistive_aniso_z_z", ["--bdir", "z", "--mode", "z"], 2),
    ("resistive_aniso_z_z_64", ["--bdir", "z", "--mode", "z", "--nx", "64"], 2),
    # Multigrid levels coarsened below the root grid, where the leaf grid is a multigrid
    # level as well
    (
        "resistive_aniso_z_z_coarsened",
        ["--bdir", "z", "--mode", "z", "--nblock", "8", "--coarsenings", "1"],
        2,
    ),
    ("resistive_aniso_z_inplane", ["--bdir", "z", "--mode", "inplane"], "par"),
    ("resistive_aniso_diag_z", ["--bdir", "diag", "--mode", "z"], "par"),
    ("resistive_aniso_diag_inplane", ["--bdir", "diag", "--mode", "inplane"], 4),
    ("resistive_aniso_stiff", ["--bdir", "diag", "--mode", "inplane"] + STIFF, 4),
    (
        "resistive_aniso_stiff_64",
        ["--bdir", "diag", "--mode", "inplane", "--nx", "64"] + STIFF,
        4,
    ),
    ("resistive_aniso_noise", ["--bdir", "z", "--noise", "8"] + STIFF, None),
    (
        "resistive_aniso_noise_64",
        ["--bdir", "z", "--noise", "8", "--nx", "64"] + STIFF,
        None,
    ),
    (
        "resistive_aniso_noise_spitzer_64",
        [
            "--bdir",
            "z",
            "--noise",
            "8",
            "--nx",
            "64",
            "--model",
            "spitzer",
            "--eta",
            "0.7",
        ]
        + STIFF,
        None,
    ),
    ("resistive_aniso_weak", ["--b0", "0.0", "--b1", "1.0e-3"], None),
    (
        "resistive_aniso_weak_spitzer",
        [
            "--b0",
            "0.0",
            "--b1",
            "1.0e-3",
            "--model",
            "spitzer",
            "--eta",
            str(ALPHA_PAR),
        ],
        None,
    ),
    (
        "resistive_aniso_explicit",
        ["--bdir", "diag", "--mode", "inplane", "--explicit", "--tlim", "5.0e-8"],
        None,
    ),
]
# Max |mode decay / backward Euler decay - 1|, measured 1.7e-9 across the field and
# 2.5e-8 along it, the O((b1 / B0)^2) change of the coefficients by the mode
MAX_RATE_ERR = 1.0e-6
# Min order of convergence of the rate across the field to D_perp k^2, measured 2.0
MIN_ORDER = 1.8
# Max |B_braginskii - B_spitzer| / b1 of the weak-field runs, measured 1.1e-13
MAX_WEAK_DIFF = 1.0e-11
# Max solver iterations. The multigrid levels apply the anisotropic correction with the
# restricted coefficients, so the broadband (noise) runs, measured 5 (32^2 and 64^2),
# take fewer iterations than the isotropic run at D_perp (6). The single modes take 3 to
# 5.
MAX_ITERS = {
    "resistive_aniso_z_z": 4,
    "resistive_aniso_z_z_64": 4,
    "resistive_aniso_stiff": 6,
    "resistive_aniso_stiff_64": 6,
    "resistive_aniso_noise": 6,
    "resistive_aniso_noise_64": 6,
    "resistive_aniso_noise_spitzer_64": 7,
}
# Max |dE / E| of the total energy, measured 2e-16 explicitly and 0 implicitly, and max
# |du_ion| over the mean ion energy, measured 1.2e-15 with heating of 3e-10 (1e-7 with
# the noise) of it
MAX_ENERGY_ERR = 1.0e-14
MAX_ION_ERR = 1.0e-13


def run_one(problem_id, generator_args):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/resistive_aniso.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(
        nranks, "mhd/resistive_aniso.rin", ["parthenon/job/problem_id=" + problem_id]
    )


def cartesian(problem_id):
    """Whether the build is UniformCartesian, from the first output of problem_id"""
    data = phdf("build/src/" + problem_id + ".out1.00000.phdf")
    return data.Coordinates == "UniformCartesian"


# Run riot
def run(**kwargs):
    for n, (problem_id, generator_args, _) in enumerate(RUNS):
        run_one(problem_id, generator_args)
        # The first run has bhat0 along z. The others have in-plane fields, which are not
        # divergence free in other coordinates, so the problem generator rejects them.
        if n == 0 and not cartesian(problem_id):
            return


def cells(data, var):
    """x, y and var, with its components first, in the cells of all blocks"""
    q = data.Get(var, flatten=False)
    if q.ndim == 4:
        q = q[:, None]
    x = np.broadcast_to(data.x[:, None, None, :], q[:, 0].shape)
    y = np.broadcast_to(data.y[:, None, :, None], q[:, 0].shape)
    return x.ravel(), y.ravel(), np.moveaxis(q, 1, 0).reshape(q.shape[1], -1)


def mode_amplitude(data, e):
    """Amplitude of the mode e sin(k . x) in the cell field"""
    x, y, b = cells(data, "c.c.bulk.bfield")
    s = mode_shape(x, y)
    return np.sum(np.dot(e, b) * s) / np.sum(s * s)


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    if not cartesian(RUNS[0][0]):
        logger.warning("Skipping " + __name__ + " outside a UniformCartesian build")
        return True
    analyze_status = True
    across = {}
    for problem_id, args, f in RUNS:
        base = "build/src/" + problem_id + ".out1."
        data0 = phdf(base + "00000.phdf")
        data = phdf(base + "final.phdf")
        hst = riot.history(problem_id)
        if any(np.isnan(c).any() for c in hst.values()):
            logger.warning(problem_id + ": NaN encountered")
            analyze_status = False
            continue
        b0 = float(args[args.index("--b0") + 1]) if "--b0" in args else 3.3e4
        divb = hst["max_divB_dx"].max() / max(b0, 1.0)
        logger.debug("{0}: max div B dx / B0 {1:g}".format(problem_id, divb))
        if not divb <= 1.0e-13:
            logger.warning("{0}: max div B dx / B0 {1:g}".format(problem_id, divb))
            analyze_status = False

        # Uniform cells, so the totals are the means over the cells
        _, _, e0 = cells(data0, "c.c.bulk.total_material_energy")
        _, _, e1 = cells(data, "c.c.bulk.total_material_energy")
        de = abs(e1.mean() - e0.mean()) / e0.mean()
        logger.debug("{0}: total energy change {1:g}".format(problem_id, de))
        if not de <= MAX_ENERGY_ERR:
            logger.warning("{0}: total energy changed by {1:g}".format(problem_id, de))
            analyze_status = False
        if "explicit" in problem_id:
            continue
        _, _, u0 = cells(data0, "c.c.bulk.internal_energy")
        _, _, u1 = cells(data, "c.c.bulk.internal_energy")
        _, _, ue0 = cells(data0, "c.c.bulk.electron_internal_energy")
        _, _, ue1 = cells(data, "c.c.bulk.electron_internal_energy")
        dion = np.abs((u1 - ue1) - (u0 - ue0)).max() / (u0 - ue0).mean()
        heating = np.abs(ue1 - ue0).max() / (u0 - ue0).mean()
        logger.debug(
            "{0}: ion energy change {1:g}, heating {2:g}".format(
                problem_id, dion, heating
            )
        )
        if not dion <= MAX_ION_ERR:
            logger.warning("{0}: ion energy changed by {1:g}".format(problem_id, dion))
            analyze_status = False

        if problem_id in MAX_ITERS:
            iters = hst["resistivity_iterations"][1:].max()
            logger.debug("{0}: max solver iterations {1:g}".format(problem_id, iters))
            if iters > MAX_ITERS[problem_id]:
                logger.warning(
                    "{0}: {1:g} solver iterations > {2:d}".format(
                        problem_id, iters, MAX_ITERS[problem_id]
                    )
                )
                analyze_status = False
        if f is None:
            continue

        mode = "z" if "--mode" not in args else args[args.index("--mode") + 1]
        e = DIRECTIONS[mode]
        ratio = mode_amplitude(data, e) / mode_amplitude(data0, e)
        _, _, d_par = cells(data, "c.c.bulk.Deta")
        _, _, w = cells(data, "c.c.bulk.Deta_aniso")
        d_par = d_par.mean()
        d_aniso = 0.5 * (w[0] + w[1] + w[2]).mean()
        nx = 64 if "--nx" in args else 32
        dx = 1.0 / nx
        lam = 2.0 * (np.sin(np.pi * dx) / (0.5 * dx)) ** 2
        weight = 0.0 if f == "par" else np.cos(np.pi * dx) ** f
        rate = (d_par + weight * d_aniso) * lam
        dt = np.diff(hst["time"])
        err = abs(ratio / np.prod(1.0 / (1.0 + rate * dt)) - 1.0)
        logger.debug(
            "{0}: D_par {1:g}, D_perp / D_par {2:g}, decay error {3:g}".format(
                problem_id, d_par, 1.0 + d_aniso / d_par, err
            )
        )
        if not err <= MAX_RATE_ERR:
            logger.warning(
                "{0}: decay error {1:g} > {2:g}".format(problem_id, err, MAX_RATE_ERR)
            )
            analyze_status = False
        if problem_id.startswith("resistive_aniso_z_z"):
            # The measured rate (uniform dt), against the continuum D_perp k^2
            rate_meas = (ratio ** (-1.0 / dt.size) - 1.0) / dt.mean()
            across[nx] = abs(rate_meas / ((d_par + d_aniso) * 8.0 * np.pi**2) - 1.0)
            logger.debug("{0}: continuum error {1:g}".format(problem_id, across[nx]))

    if 32 in across and 64 in across:
        order = np.log2(across[32] / across[64])
        logger.debug("Order of the rate across the field {0:g}".format(order))
        if not order >= MIN_ORDER:
            logger.warning("Convergence order {0:g} < {1:g}".format(order, MIN_ORDER))
            analyze_status = False

    # The weak-field braginskii run against the Spitzer run
    b = [
        cells(phdf("build/src/" + p + ".out1.final.phdf"), "c.c.bulk.bfield")[2]
        for p in ("resistive_aniso_weak", "resistive_aniso_weak_spitzer")
    ]
    diff = np.abs(b[0] - b[1]).max() / 1.0e-3
    logger.debug("Weak field braginskii - spitzer {0:g}".format(diff))
    if not diff <= MAX_WEAK_DIFF:
        logger.warning(
            "Weak field braginskii and spitzer differ by {0:g} > {1:g}".format(
                diff, MAX_WEAK_DIFF
            )
        )
        analyze_status = False
    return analyze_status
