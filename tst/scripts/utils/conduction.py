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

"""Shared pieces of the thermal-conduction regression tests.

The tests run the conduction_analytic problem generator, which appends one row per run
to build/src/<problem_id>-errs.dat:

  Nx1 Nx2 Nx3 Ncycle T-L1 Electron-Energy Total-Energy Decay-L1

T-L1 is the volume-averaged L1 error of the conducting species' temperature against the
analytic Fourier-mode solution, the energy columns are the relative changes of the total
electron and material energies, and Decay-L1 is the L1 norm of the analytic change
T(t) - T(0). Accuracy is judged relative to Decay-L1: an absolute L1 tolerance cannot
distinguish a correct solve from no solve at all when the mode decays only a little.
"""

import os

import numpy as np

import scripts.utils.riot as riot

# Mesh of the 3D Fourier-mode tests: 32^3 cells in 8^3-cell blocks, with a statically
# refined region so that the coarse/fine conduction fluxes are exercised.
FOURIER_MODE_3D_ARGUMENTS = [
    "parthenon/mesh/nx1=32",
    "parthenon/mesh/nx2=32",
    "parthenon/mesh/nx3=32",
    "parthenon/mesh/x2min=-5",
    "parthenon/mesh/x2max=5",
    "parthenon/mesh/x3min=-5",
    "parthenon/mesh/x3max=5",
    "parthenon/meshblock/nx1=8",
    "parthenon/meshblock/nx2=8",
    "parthenon/meshblock/nx3=8",
    "parthenon/static_refinement0/x1min=-2.5",
    "parthenon/static_refinement0/x1max=0.0",
    "parthenon/static_refinement0/x2min=-2.5",
    "parthenon/static_refinement0/x2max=2.5",
    "parthenon/static_refinement0/x3min=-2.5",
    "parthenon/static_refinement0/x3max=2.5",
    "parthenon/output1/dt=-1",
    "conduction_analytic/nx=2",
    "conduction_analytic/ny=2",
    "conduction_analytic/nz=2",
]


def errs_file(problem_id):
    return "build/src/" + problem_id + "-errs.dat"


def remove_errs(problem_id):
    """Remove a stale error file so that analyze() reads this run's row only."""
    if os.path.exists(errs_file(problem_id)):
        os.remove(errs_file(problem_id))


def run(file_id, problem_id, nranks, arguments=()):
    """Generate the input deck file_id.py and run it as problem_id."""
    riot.generate(file_id + ".py")
    remove_errs(problem_id)
    riot.mpirun(
        nranks,
        file_id + ".rin",
        ["parthenon/job/problem_id=" + problem_id] + list(arguments),
    )


def last_errors(problem_id):
    """The last row of <problem_id>-errs.dat as a dict."""
    row = np.loadtxt(errs_file(problem_id), dtype=np.float64, ndmin=2)[-1]
    return {
        "l1": row[4],
        "electron_energy": row[5],
        "total_energy": row[6],
        "decay": row[7],
    }


def within(logger, label, value, tolerance):
    """value <= tolerance, treating NaN and inf as failures."""
    if np.isfinite(value) and value <= tolerance:
        return True
    logger.warning(f"{label} = {value:.15e} exceeds tolerance {tolerance:.3e}")
    return False


def check_energy(logger, errors, tolerance=1.0e-12):
    """Total electron and material energy are conserved to roundoff."""
    electron = within(
        logger, "electron energy change", errors["electron_energy"], tolerance
    )
    total = within(logger, "total energy change", errors["total_energy"], tolerance)
    return electron and total


def check_decay(logger, errors, relative_tolerance):
    """The temperature error is a small fraction of the analytic change T(t) - T(0).

    A run in which conduction does nothing has error/decay = 1.
    """
    decay = errors["decay"]
    if not (np.isfinite(decay) and decay > 0.0):
        logger.warning(f"analytic decay L1 = {decay:.15e} must be positive")
        return False
    return within(
        logger,
        "temperature L1 error / analytic decay",
        errors["l1"] / decay,
        relative_tolerance,
    )
