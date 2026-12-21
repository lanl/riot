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
# Regression test for the thermoelectric coupling of the generalized Ohm's law in fully
# ionized hydrogen, with the coefficients from the output:
#  - seebeck: with bhat = x and the electron temperature mode A sin(k . x), k = 2 pi (1,
#    1), the Seebeck EMF of T_e^n generates in each step
#      dB_z = dt s_x^2 (sin(2 pi dx) / dx)^2 A_n sin(k . x),
#    s_x^2 = chi k_B (beta_par - beta_perp), the centred cell gradients and the
#    averages to the edges included. The mode decays by conduction at the backward Euler
#    rate, A_n = A_0 r^n. The magnetic diffusivity is scaled down so the field does not
#    diffuse.
#  - seebeck_b0: at B = 0, beta is isotropic and uniform, so the EMF is a gradient and
#    no field is generated, to round-off.
#  - peltier, peltier_40: with B = b1 sin(2 pi x) z (Hall parameter <= 2e-3, so beta is
#    isotropic and uniform up to 1e-6) and T_e = T (1 + A sin(2 pi y)), the work J . E_s
#    of the Seebeck EMF on the electrons, of amplitude
#      H = dt chi k_B beta (2 pi)^2 b1 sum_n A_n,
#    in the mode cos(2 pi x) cos(2 pi y) of the electron energy, cancels the Peltier
#    heating, up to the split in time: the EMF is of T_e^n and the Peltier flux of
#    T_e^(n+1). The remainder is about H (1 - r) r^(N-1), the last factor the conduction
#    of the remainder, so first order in dt, and is checked against it at 10 and 40 steps.
# Every run checks that the total and ion energies are unchanged to round-off. Only
# meaningful in a UniformCartesian build; skipped otherwise.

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

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
PELTIER = ["--case", "peltier", "--b0", "0.0", "--b1", "10.0", "--amp", "1.0e-2"]
# (problem_id, generator arguments). The first run decides whether the build is
# UniformCartesian, so it is at B = 0, which is divergence free in any coordinates.
RUNS = [
    (
        "thermoelectric_seebeck_b0",
        ["--case", "seebeck", "--b0", "0.0", "--amp", "1.0e-2"],
    ),
    ("thermoelectric_seebeck", ["--case", "seebeck", "--eta", "1.0e-6"]),
    ("thermoelectric_peltier", PELTIER),
    ("thermoelectric_peltier_40", PELTIER + ["--nsteps", "40"]),
]
# Max |B_z / prediction - 1| of the Seebeck mode, measured 4.5e-8
MAX_SEEBECK_ERR = 1.0e-6
# Max |B| at B = 0 over the field the anisotropic Seebeck scale would generate, measured
# 5e-16
MAX_B0_FIELD = 1.0e-10
# Range of the remainder of the Peltier cancellation over its estimate, measured 0.91 (10
# steps) and 0.96 (40 steps)
PELTIER_RANGE = (0.85, 1.1)
# Min order of the remainder in dt, measured 0.96
MIN_ORDER = 0.9
# Max |dE / E| of the total energy, measured 4e-16, and max |du_ion| over the mean ion
# energy, measured 3e-15
MAX_ENERGY_ERR = 1.0e-14
MAX_ION_ERR = 1.0e-13


def run_one(problem_id, generator_args):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/thermoelectric.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(
        nranks, "mhd/thermoelectric.rin", ["parthenon/job/problem_id=" + problem_id]
    )


def cartesian(problem_id):
    """Whether the build is UniformCartesian, from the first output of problem_id"""
    data = phdf("build/src/" + problem_id + ".out1.00000.phdf")
    return data.Coordinates == "UniformCartesian"


# Run riot
def run(**kwargs):
    for n, (problem_id, generator_args) in enumerate(RUNS):
        run_one(problem_id, generator_args)
        # The coordinates of the first run decide whether the others are meaningful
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


def amplitude(f, shape):
    """Amplitude of the mode shape in f"""
    return np.sum(f * shape) / np.sum(shape * shape)


def history_amplitudes(a0, a1, nsteps):
    """sum_n A_n over the steps of a mode decaying at a uniform rate, and the rate r"""
    r = (a1 / a0) ** (1.0 / nsteps)
    return a0 * np.sum(r ** np.arange(nsteps)), r


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    if not cartesian(RUNS[0][0]):
        logger.warning("Skipping " + __name__ + " outside a UniformCartesian build")
        return True
    analyze_status = True
    remainder = {}
    for problem_id, args in RUNS:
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

        x, y, t0 = cells(data0, "c.c.bulk.electron_temperature")
        _, _, t1 = cells(data, "c.c.bulk.electron_temperature")
        _, _, b = cells(data, "c.c.bulk.bfield")
        _, _, beta = cells(data, "c.c.bulk.thermoelectric_perp")
        _, _, s = cells(data, "c.c.bulk.thermoelectric_aniso")
        dt = np.diff(hst["time"])
        nsteps = dt.size
        dx = 1.0 / np.unique(x).size
        if "peltier" in problem_id:
            shape = np.sin(2.0 * np.pi * y)
        else:
            shape = np.sin(2.0 * np.pi * (x + y))
        sum_a, r = history_amplitudes(
            amplitude(t0[0], shape), amplitude(t1[0], shape), nsteps
        )

        if problem_id == "thermoelectric_seebeck":
            lam = (np.sin(2.0 * np.pi * dx) / dx) ** 2
            pred = dt.mean() * s[0].mean() ** 2 * lam * sum_a
            err = abs(amplitude(b[2], shape) / pred - 1.0)
            logger.debug("{0}: Seebeck field error {1:g}".format(problem_id, err))
            if not err <= MAX_SEEBECK_ERR:
                logger.warning(
                    "{0}: Seebeck field error {1:g} > {2:g}".format(
                        problem_id, err, MAX_SEEBECK_ERR
                    )
                )
                analyze_status = False
        elif problem_id == "thermoelectric_seebeck_b0":
            # The field the mode would generate with s_x^2 = beta
            scale = dt.mean() * beta[0].mean() * (2.0 * np.pi) ** 2 * sum_a
            field = np.abs(b).max() / scale
            logger.debug("{0}: field at B = 0 {1:g}".format(problem_id, field))
            if not field <= MAX_B0_FIELD:
                logger.warning(
                    "{0}: field at B = 0 {1:g} > {2:g}".format(
                        problem_id, field, MAX_B0_FIELD
                    )
                )
                analyze_status = False
        else:
            # The B_z mode b1 sin(2 pi x) barely diffuses, so the mean of its amplitudes
            _, _, bz0 = cells(data0, "c.c.bulk.bfield")
            sx = np.sin(2.0 * np.pi * x)
            b1 = 0.5 * (amplitude(bz0[2], sx) + amplitude(b[2], sx))
            work = dt.mean() * beta[0].mean() * (2.0 * np.pi) ** 2 * b1 * sum_a
            cc = np.cos(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
            rem = amplitude(ue1[0] - ue0[0], cc) / work
            ratio = rem / ((1.0 - r) * r ** (nsteps - 1))
            remainder[nsteps] = rem
            logger.debug(
                "{0}: Peltier remainder {1:g}, over its estimate {2:g}".format(
                    problem_id, rem, ratio
                )
            )
            if not PELTIER_RANGE[0] <= ratio <= PELTIER_RANGE[1]:
                logger.warning(
                    "{0}: Peltier remainder over its estimate {1:g} outside {2}".format(
                        problem_id, ratio, PELTIER_RANGE
                    )
                )
                analyze_status = False

    if 10 in remainder and 40 in remainder:
        order = np.log(remainder[10] / remainder[40]) / np.log(4.0)
        logger.debug("Order of the Peltier remainder in dt {0:g}".format(order))
        if not order >= MIN_ORDER:
            logger.warning("Peltier order {0:g} < {1:g}".format(order, MIN_ORDER))
            analyze_status = False
    return analyze_status
