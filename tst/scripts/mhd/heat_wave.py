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
# Regression test for the nonlinear electron conduction step of the generalized Ohm's
# law: the planar Zel'dovich heat wave of kappa ~ T^5/2, in 10 steps of about 450
# explicit diffusion times each. The converged nonlinear step must track the
# self-similar solution (L1 error and front position), where the linearized step (a
# single iteration), with kappa frozen at T^n, stalls the front. With a constant kappa a
# single iteration must reproduce the linearized electron conduction of the ionization
# package to the solver tolerance, and the electron and total energies must be conserved to round-off whether or not the
# iterations converge (the energies are updated by the divergence of the heat flux). The
# iterations of each step, from the history, are bounded, and the error decreases with
# the step. With the Newton Jacobian (electron_conduction_newton) the step must converge
# to the same solution in fewer iterations, as it must when it stops on the residual
# (electron_conduction_residual_tolerance) alone. With the heat flux limiter, a large f
# must reproduce the unlimited step, and in a single limited step the flux through each
# face, from the energy change, must be the flux of the final temperature with the cell
# limiter of the initial temperature, about f n_e k_B T_e v_te at most. With a level of
# static refinement the decay of a cosine of constant kappa, whose gradient peaks at the
# fine-coarse boundaries, must be more accurate than without it, which needs the ghosts of
# the boundaries to interpolate T_e linearly, and the Newton step must track the wave
# across the boundaries.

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
from heat_wave import cosine_solution, solution, start_time

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
XF0 = 0.3
TFLOOR = 1.0e-3
# One step of the front growing by 1.2, with the heat flux bounded by 0.3 T^(3/2), where
# the unlimited flux peaks at 1.5
FLUX_LIMIT = 0.3
LIMITED = ["--nsteps", "1", "--growth", "1.2", "--flux_limit", str(FLUX_LIMIT)]
# The cosine, in 10 steps of dt = 0.005 on 64 cells
COSINE = ["--iterations", "60", "--cosine", "--nx", "64"]
COSINE_DT = 0.005
# (problem_id, generator arguments)
RUNS = [
    ("heat_wave_one", ["--iterations", "1"]),
    ("heat_wave_constant", ["--iterations", "1", "--model", "constant"]),
    ("heat_wave_ionization", ["--ionization"]),
    ("heat_wave", ["--iterations", "60"]),
    ("heat_wave_20", ["--iterations", "60", "--nsteps", "20"]),
    ("heat_wave_loose", ["--iterations", "3", "--tol", "1.0e-2"]),
    ("heat_wave_newton", ["--iterations", "60", "--newton"]),
    (
        "heat_wave_residual",
        ["--iterations", "60", "--newton", "--tol", "0", "--rtol", "1e-10"],
    ),
    ("heat_wave_nolimit", ["--iterations", "60", "--flux_limit", "1.0e30"]),
    ("heat_wave_limited", ["--iterations", "60"] + LIMITED),
    ("heat_wave_limited_newton", ["--iterations", "60", "--newton"] + LIMITED),
    ("heat_wave_smr", ["--iterations", "60", "--newton", "--smr", "0.25"]),
    ("heat_wave_cosine", COSINE),
    ("heat_wave_cosine_smr", COSINE + ["--smr", "0.5"]),
]
# Max L1 error of the converged runs over the L1 norm of the solution, measured 0.0246
# (10 steps) and 0.0140 (20 steps), and min of the linearized run (one iteration),
# measured 0.309
MAX_L1 = {
    "heat_wave": 0.03,
    "heat_wave_20": 0.017,
    "heat_wave_newton": 0.03,
    "heat_wave_residual": 0.03,
    "heat_wave_smr": 0.03,
}
MIN_L1_LINEAR = 0.2
# Max |T_constant - T_ionization| / T_c of the linearized steps of constant kappa
# (measured 1.1e-14)
MAX_ONE_DIFF = 1.0e-10
# Max relative change of the electron and total energies, measured 3.6e-16
MAX_ENERGY_ERR = 1.0e-14
# Max nonlinear iterations of a step, measured 35 (10 steps) and 30 (20 steps), below the
# limit of 60, so the runs converge, and 11 with the Newton Jacobian. With the limiter,
# fixed for the step, measured 11 and 4 (Newton); a limiter of each iterate took 52 and 50.
MAX_ITERS = {
    "heat_wave": 40,
    "heat_wave_20": 35,
    "heat_wave_newton": 14,
    "heat_wave_residual": 14,
    "heat_wave_limited": 14,
    "heat_wave_limited_newton": 6,
    "heat_wave_smr": 14,
}
# Max |T_newton - T_picard| / T_c, the two converged to the tolerance, measured 7.4e-9
MAX_NEWTON_DIFF = 1.0e-7
# Max |T_residual - T_newton| / T_c, the first converged on the residual alone to 1e-10,
# in one iteration more, measured 1.1e-8
MAX_RESIDUAL_DIFF = 1.0e-7
# Max |T_nolimit - T| / T_c at f = 1e30, measured 0
MAX_NOLIMIT_DIFF = 1.0e-12
# Max |q - q_limited| / max |q| of the flux through the faces in the limited step, q from
# the change of the electron energy beyond the face and q_limited the flux at the final T
# with the limiter of the initial T, measured 5.6e-7 and 5.6e-7 (Newton)
MAX_LIMIT_ERR = 5.0e-6
# Max |q| / F q_fs of the limited step, measured 1.002, at the front, where a cell ahead
# of it heats from the floor within the step, beyond the limiter of its initial T
MAX_BOUND = 1.1
# Min max |q_SH| / max |q| of the limited step, so the limiter acts, measured 8.7
MIN_LIMITING = 4.0
# Max L1 error of the cosine on the uniform cells, measured 2.97e-5, and max L1 error
# with the refinement over that, measured 0.52, 1.93 with the coarse T_e in the ghosts of
# the fine-coarse boundaries and 31 with their face fluxes rescaled for it
MAX_COSINE_L1 = 4.0e-5
MAX_COSINE_SMR_RATIO = 0.75


def run_one(problem_id, generator_args):
    logger.debug("Generating input " + __name__ + " " + problem_id)
    riot.generate("mhd/heat_wave.py", generator_args)
    # Parthenon appends to an existing history file, so remove one left by a previous
    # run in a reused build directory
    hst = "build/src/" + problem_id + ".out0.hst"
    if os.path.exists(hst):
        os.remove(hst)
    logger.debug("Runnning test " + __name__ + " " + problem_id)
    riot.mpirun(nranks, "mhd/heat_wave.rin", ["parthenon/job/problem_id=" + problem_id])


# Run riot
def run(**kwargs):
    for problem_id, generator_args in RUNS:
        run_one(problem_id, generator_args)


def front(x, temp):
    """Outermost cell center above a tenth of the peak"""
    return np.abs(x[temp > 0.1 * temp.max()]).max()


def check_limited(problem_id, data0, data, n=2.5):
    """The flux through each face over the single step, from the electron energy gained
    beyond it, against the limited flux of the final T, -(phi_L T_L^n + phi_R T_R^n) / 2
    (T_R - T_L) / dx, with the cell limiter of the initial T, phi = 1 / (1 + g) and g the
    larger over the two faces of the cell of the unlimited face flux over F q_fs, and
    about below F q_fs, q_fs = (T_L^(3/2) + T_R^(3/2)) / 2"""
    status = True
    x = data.x.ravel()
    dx = x[1] - x[0]
    temp = data.Get("c.c.bulk.electron_temperature").ravel()
    var = "c.c.bulk.electron_internal_energy"
    de = (data.Get(var).ravel() - data0.Get(var).ravel()) * dx
    q = np.cumsum(de[::-1])[::-1][1:] / data.Time

    def face_flux(t):
        return -0.5 * (t[1:] ** n + t[:-1] ** n) * np.diff(t) / dx

    # The faces of each cell of the initial T, periodic
    temp0 = data0.Get("c.c.bulk.electron_temperature").ravel()
    temp0 = np.concatenate(([temp0[-1]], temp0, [temp0[0]]))
    g0 = np.abs(face_flux(temp0)) / (
        0.5 * FLUX_LIMIT * (temp0[1:] ** 1.5 + temp0[:-1] ** 1.5)
    )
    phi = 1.0 / (1.0 + np.maximum(g0[:-1], g0[1:]))
    kappa = phi * temp**n
    q_sh = face_flux(temp)
    q_fs = 0.5 * (temp[1:] ** 1.5 + temp[:-1] ** 1.5)
    q_lim = -0.5 * (kappa[1:] + kappa[:-1]) * np.diff(temp) / dx
    err = np.abs(q - q_lim).max() / np.abs(q_lim).max()
    limiting = np.abs(q_sh).max() / np.abs(q).max()
    bound = (np.abs(q) / (FLUX_LIMIT * q_fs)).max()
    logger.debug(
        "{0}: limited flux error {1:g}, max |q_SH| / max |q| {2:g}, max |q| / F q_fs "
        "{3:g}".format(problem_id, err, limiting, bound)
    )
    if not err <= MAX_LIMIT_ERR:
        logger.warning(
            "{0}: limited flux error {1:g} > {2:g}".format(
                problem_id, err, MAX_LIMIT_ERR
            )
        )
        status = False
    if not limiting >= MIN_LIMITING:
        logger.warning(
            "{0}: max |q_SH| / max |q| {1:g} < {2:g}, the limiter barely acts".format(
                problem_id, limiting, MIN_LIMITING
            )
        )
        status = False
    if not bound <= MAX_BOUND:
        logger.warning("{0}: |q| / F q_fs reaches {1:g}".format(problem_id, bound))
        status = False
    return status


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    analyze_status = True
    final = {}
    cosine = {}
    for problem_id, args in RUNS:
        base = "build/src/" + problem_id + ".out1."
        data0 = phdf(base + "00000.phdf")
        data = phdf(base + "final.phdf")
        x = data.x.ravel()
        dx = np.diff(data.xf, axis=1).ravel()
        temp = data.Get("c.c.bulk.electron_temperature").ravel()
        final[problem_id] = temp
        if np.isnan(temp).any():
            logger.warning(problem_id + ": NaN encountered")
            analyze_status = False
            continue

        # The ionization step updates the energies by rho c_ve delta, conservative only
        # to the solver tolerance (measured 3e-13).
        checked = ["electron_internal_energy", "total_material_energy"]
        for var in [] if problem_id == "heat_wave_ionization" else checked:
            e0 = (data0.Get("c.c.bulk." + var).ravel() * dx).sum()
            de = abs((data.Get("c.c.bulk." + var).ravel() * dx).sum() - e0) / e0
            logger.debug("{0}: {1} change {2:g}".format(problem_id, var, de))
            if not de <= MAX_ENERGY_ERR:
                logger.warning("{0}: {1} changed by {2:g}".format(problem_id, var, de))
                analyze_status = False

        if "cosine" in problem_id:
            exact = cosine_solution(x, data.Time, COSINE_DT)
            cosine[problem_id] = (np.abs(temp - exact) * dx).sum()
            logger.debug("{0}: L1 error {1:g}".format(problem_id, cosine[problem_id]))
            continue
        exact = solution(x, start_time(XF0) + data.Time, XF0, TFLOOR)
        l1 = (np.abs(temp - exact) * dx).sum() / (exact * dx).sum()
        logger.debug(
            "{0}: L1 error {1:g}, front {2:g} (exact {3:g})".format(
                problem_id, l1, front(x, temp), front(x, exact)
            )
        )
        if problem_id in MAX_L1:
            if not l1 <= MAX_L1[problem_id]:
                logger.warning(
                    "{0}: L1 error {1:g} > {2:g}".format(
                        problem_id, l1, MAX_L1[problem_id]
                    )
                )
                analyze_status = False
            if not abs(front(x, temp) - front(x, exact)) <= 1.01 * dx.max():
                logger.warning(
                    "{0}: front {1:g}, exact {2:g}".format(
                        problem_id, front(x, temp), front(x, exact)
                    )
                )
                analyze_status = False
        if problem_id == "heat_wave_one" and not l1 >= MIN_L1_LINEAR:
            logger.warning(
                "{0}: L1 error {1:g} < {2:g}, the test no longer discriminates".format(
                    problem_id, l1, MIN_L1_LINEAR
                )
            )
            analyze_status = False

        if "limited" in problem_id:
            analyze_status &= check_limited(problem_id, data0, data)

        if problem_id in MAX_ITERS:
            hst = riot.history(problem_id)
            iters = hst["electron_conduction_iterations"][1:].max()
            logger.debug("{0}: max iterations {1:g}".format(problem_id, iters))
            if iters > MAX_ITERS[problem_id]:
                logger.warning(
                    "{0}: {1:g} iterations > {2:d}".format(
                        problem_id, iters, MAX_ITERS[problem_id]
                    )
                )
                analyze_status = False

    l1, l1_smr = cosine["heat_wave_cosine"], cosine["heat_wave_cosine_smr"]
    if not l1 <= MAX_COSINE_L1:
        logger.warning("Cosine L1 error {0:g} > {1:g}".format(l1, MAX_COSINE_L1))
        analyze_status = False
    if not l1_smr <= MAX_COSINE_SMR_RATIO * l1:
        logger.warning(
            "Cosine L1 error {0:g} with the refinement, over {1:g} times {2:g} "
            "without".format(l1_smr, MAX_COSINE_SMR_RATIO, l1)
        )
        analyze_status = False

    diff = np.abs(final["heat_wave_constant"] - final["heat_wave_ionization"]).max()
    logger.debug("One iteration - ionization linearized step {0:g}".format(diff))
    if not diff <= MAX_ONE_DIFF:
        logger.warning(
            "One iteration differs from the ionization step by {0:g} > {1:g}".format(
                diff, MAX_ONE_DIFF
            )
        )
        analyze_status = False

    diff = np.abs(final["heat_wave_newton"] - final["heat_wave"]).max()
    logger.debug("Newton - Picard {0:g}".format(diff))
    if not diff <= MAX_NEWTON_DIFF:
        logger.warning(
            "Newton and Picard iterations differ by {0:g} > {1:g}".format(
                diff, MAX_NEWTON_DIFF
            )
        )
        analyze_status = False

    diff = np.abs(final["heat_wave_residual"] - final["heat_wave_newton"]).max()
    logger.debug("residual - change convergence {0:g}".format(diff))
    if not diff <= MAX_RESIDUAL_DIFF:
        logger.warning(
            "Convergence on the residual differs from that on the change by "
            "{0:g} > {1:g}".format(diff, MAX_RESIDUAL_DIFF)
        )
        analyze_status = False

    diff = np.abs(final["heat_wave_nolimit"] - final["heat_wave"]).max()
    logger.debug("f = 1e30 - no limiter {0:g}".format(diff))
    if not diff <= MAX_NOLIMIT_DIFF:
        logger.warning(
            "f = 1e30 differs from no limiter by {0:g} > {1:g}".format(
                diff, MAX_NOLIMIT_DIFF
            )
        )
        analyze_status = False
    return analyze_status
