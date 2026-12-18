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
# Regression test for the conductivity tensor of the braginskii electron conduction
# model: the implicit decay of an electron temperature mode sin(k . x), k = 2 pi (1, 1),
# in a uniform field B0 (Hall parameter 1.7, kappa_par / kappa_perp 6.7) in fully ionized
# hydrogen. On the uniform grid with uniform coefficients the mode is an eigenvector of
# the discrete operator, with rate
#   (Dcell lam + (a_x + a_y)^2 (sin(2 pi dx) / dx)^2) / (dt diag_loc),
#   lam = 2 (sin(pi dx) / (dx / 2))^2,
# where Dcell = dt kappa_perp is the isotropic part, a = sqrt(dt (kappa_par -
# kappa_perp)) bhat0 and W = a a^T the correction (Daniso, in Voigt order), which takes
# centred cell gradients, and diag_loc the heat capacity. The decay of the mode is checked against the backward
# Euler decay at this rate, with the coefficients from the output, for bhat0 along z and
# across k, where the mode decays as in the isotropic model, and along k and along x,
# which exercise the correction, the latter with its cross terms. The rate along k is
# also checked to converge to the continuum kappa_par k^2 / C at second order, and the
# Newton Jacobian must give the same decay. Every run checks that the total and ion
# energies are unchanged to round-off. With B = 0 the model must reproduce the
# Spitzer-Harm model (kappa_par of Z = 1) to round-off. The solver iterations of each
# step, from the history, are bounded at two resolutions, also with a broad spectrum of
# modes. Only meaningful in a UniformCartesian build; skipped otherwise.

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
from conduction_aniso import mode_shape

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
# Two steps of a broad spectrum of modes
NOISE = ["--bdir", "x", "--noise", "8", "--nsteps", "2"]
# (problem_id, generator arguments, whether to check the decay of the mode)
RUNS = [
    ("conduction_aniso_z", ["--bdir", "z"], True),
    ("conduction_aniso_perp", ["--bdir", "perp"], True),
    ("conduction_aniso_par", ["--bdir", "par"], True),
    ("conduction_aniso_par_64", ["--bdir", "par", "--nx", "64"], True),
    # Multigrid levels coarsened below the root grid, where the leaf grid is a multigrid
    # level as well
    (
        "conduction_aniso_par_coarsened",
        ["--bdir", "par", "--nblock", "8", "--coarsenings", "1"],
        True,
    ),
    ("conduction_aniso_par_newton", ["--bdir", "par", "--newton"], True),
    ("conduction_aniso_x", ["--bdir", "x"], True),
    ("conduction_aniso_noise", NOISE, False),
    ("conduction_aniso_noise_64", NOISE + ["--nx", "64"], False),
    ("conduction_aniso_b0", ["--b0", "0.0", "--bdir", "x"], False),
    ("conduction_aniso_b0_spitzer", ["--b0", "0.0", "--model", "spitzer"], False),
]
# Max |mode decay / backward Euler decay - 1|, measured 4e-11 (z, perp), 1.3e-9 (x)
# and 1.7e-9 (par)
MAX_RATE_ERR = 1.0e-8
# Min order of convergence of the rate along k to kappa_par k^2 / C, measured 1.96
MIN_ORDER = 1.8
# Max |T_braginskii - T_spitzer| / T at B = 0, measured 0
MAX_B0_DIFF = 1.0e-14
# Max linear solver iterations of a nonlinear iteration. The multigrid levels restrict W
# and apply the correction, so they stay near the isotropic counts: measured 5 for
# bhat0 along z, 5 (32^2) and 7 (64^2) for bhat0 along k, and 10 (32^2) and 12 (64^2)
# for the noise, against 6 for the single mode at B = 0
MAX_ITERS = {
    "conduction_aniso_z": 8,
    "conduction_aniso_par": 8,
    "conduction_aniso_par_coarsened": 8,
    "conduction_aniso_par_64": 10,
    "conduction_aniso_noise": 14,
    "conduction_aniso_noise_64": 16,
}
# Max |dE / E| of the total energy, measured 0, and max |du_ion| over the mean ion
# energy, measured 1e-15
MAX_ENERGY_ERR = 1.0e-14
MAX_ION_ERR = 1.0e-13


def run_one(problem_id, generator_args):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/conduction_aniso.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(
        nranks, "mhd/conduction_aniso.rin", ["parthenon/job/problem_id=" + problem_id]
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


def mode_amplitude(data):
    """Amplitude of the mode sin(k . x) in the electron temperature"""
    x, y, t = cells(data, "c.c.bulk.electron_temperature")
    s = mode_shape(x, y)
    return np.sum((t[0] - t[0].mean()) * s) / np.sum(s * s)


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    if not cartesian(RUNS[0][0]):
        logger.warning("Skipping " + __name__ + " outside a UniformCartesian build")
        return True
    analyze_status = True
    continuum = {}
    for problem_id, args, check_decay in RUNS:
        base = "build/src/" + problem_id + ".out1."
        data0 = phdf(base + "00000.phdf")
        data = phdf(base + "final.phdf")
        hst = riot.history(problem_id)
        if any(np.isnan(c).any() for c in hst.values()):
            logger.warning(problem_id + ": NaN encountered")
            analyze_status = False
            continue

        # Uniform cells, so the totals are the means over the cells
        _, _, e0 = cells(data0, "c.c.bulk.total_material_energy")
        _, _, e1 = cells(data, "c.c.bulk.total_material_energy")
        de = abs(e1.mean() - e0.mean()) / e0.mean()
        _, _, u0 = cells(data0, "c.c.bulk.internal_energy")
        _, _, u1 = cells(data, "c.c.bulk.internal_energy")
        _, _, ue0 = cells(data0, "c.c.bulk.electron_internal_energy")
        _, _, ue1 = cells(data, "c.c.bulk.electron_internal_energy")
        dion = np.abs((u1 - ue1) - (u0 - ue0)).max() / (u0 - ue0).mean()
        logger.debug(
            "{0}: total energy change {1:g}, ion energy change {2:g}".format(
                problem_id, de, dion
            )
        )
        if not de <= MAX_ENERGY_ERR:
            logger.warning("{0}: total energy changed by {1:g}".format(problem_id, de))
            analyze_status = False
        if not dion <= MAX_ION_ERR:
            logger.warning("{0}: ion energy changed by {1:g}".format(problem_id, dion))
            analyze_status = False

        iters = hst["electron_conduction_solver_iterations"][1:].max()
        logger.debug("{0}: max solver iterations {1:g}".format(problem_id, iters))
        if problem_id in MAX_ITERS and iters > MAX_ITERS[problem_id]:
            logger.warning(
                "{0}: {1:g} solver iterations > {2:d}".format(
                    problem_id, iters, MAX_ITERS[problem_id]
                )
            )
            analyze_status = False
        if not check_decay:
            continue

        ratio = mode_amplitude(data) / mode_amplitude(data0)
        _, _, d_cell = cells(data, "gol.Dcell")
        _, _, c = cells(data, "gol.diag_loc")
        # W = a a^T in Voigt order (xx, yy, zz, yz, zx, xy)
        _, _, w = cells(data, "gol.Daniso")
        d_cell, c, w = d_cell.mean(), c.mean(), w.mean(axis=1)
        nx = 64 if "--nx" in args else 32
        dx = 1.0 / nx
        lam = 2.0 * (np.sin(np.pi * dx) / (0.5 * dx)) ** 2
        lam_c = (np.sin(2.0 * np.pi * dx) / dx) ** 2
        dt = np.diff(hst["time"])
        # The coefficients are of the last step, dt[-1]
        rate = (d_cell * lam + (w[0] + w[1] + 2.0 * w[5]) * lam_c) / (dt[-1] * c)
        err = abs(ratio / np.prod(1.0 / (1.0 + rate * dt)) - 1.0)
        logger.debug(
            "{0}: kappa_par / kappa_perp {1:g}, decay error {2:g}".format(
                problem_id, 1.0 + w[:3].sum() / d_cell, err
            )
        )
        if not err <= MAX_RATE_ERR:
            logger.warning(
                "{0}: decay error {1:g} > {2:g}".format(problem_id, err, MAX_RATE_ERR)
            )
            analyze_status = False
        if problem_id in ("conduction_aniso_par", "conduction_aniso_par_64"):
            # The measured rate (uniform dt), against the continuum kappa_par k^2 / C
            rate_meas = (ratio ** (-1.0 / dt.size) - 1.0) / dt.mean()
            rate_cont = (d_cell + w[:3].sum()) * 8.0 * np.pi**2 / (dt[-1] * c)
            continuum[nx] = abs(rate_meas / rate_cont - 1.0)
            logger.debug("{0}: continuum error {1:g}".format(problem_id, continuum[nx]))

    if 32 in continuum and 64 in continuum:
        order = np.log2(continuum[32] / continuum[64])
        logger.debug("Order of the rate along the field {0:g}".format(order))
        if not order >= MIN_ORDER:
            logger.warning("Convergence order {0:g} < {1:g}".format(order, MIN_ORDER))
            analyze_status = False

    # The braginskii run at B = 0 against the Spitzer-Harm run
    t = [
        cells(
            phdf("build/src/" + p + ".out1.final.phdf"),
            "c.c.bulk.electron_temperature",
        )[2][0]
        for p in ("conduction_aniso_b0", "conduction_aniso_b0_spitzer")
    ]
    diff = (np.abs(t[0] - t[1]) / t[1]).max()
    logger.debug("B = 0 braginskii - spitzer {0:g}".format(diff))
    if not diff <= MAX_B0_DIFF:
        logger.warning(
            "B = 0 braginskii and spitzer differ by {0:g} > {1:g}".format(
                diff, MAX_B0_DIFF
            )
        )
        analyze_status = False
    return analyze_status
