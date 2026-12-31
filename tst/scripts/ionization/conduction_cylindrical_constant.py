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

# Regression test: a constant temperature must stay exactly constant under electron
# conduction in r-z cylindrical coordinates (no spurious geometric or coarse/fine fluxes),
# on a mesh with a statically refined region and outflow z boundaries. Runs the axial
# deck with a zero-amplitude mode. Only meaningful in a
# -DPARTHENON_COORDINATES=UniformCylindrical build; it passes trivially otherwise.

import logging

import numpy as np
from phdf import phdf

import scripts.utils.conduction as conduction

file_id = "ionization/conduction_cylindrical_axial"
problem_id = "conduction_cylindrical_constant"
logger = logging.getLogger("riot" + __name__[7:])
tolerance = 1.0e-13


def run(**kwargs):
    logger.debug("Runnning test " + __name__)
    conduction.run(
        file_id,
        problem_id,
        4,
        [
            "parthenon/output1/dt=1.0e-3",
            "parthenon/time/tlim=1.0e-3",
            "parthenon/time/ncycle_out=10",
            "parthenon/time/dt_force=1.0e-4",
            "parthenon/mesh/nx1=32",
            "parthenon/mesh/nx2=16",
            "parthenon/mesh/x2min=-0.5",
            "parthenon/mesh/x2max=0.5",
            "parthenon/mesh/ix2_bc=outflow",
            "parthenon/mesh/ox2_bc=outflow",
            "parthenon/meshblock/nx2=8",
            "parthenon/static_refinement0/x1max=0.5",
            "parthenon/static_refinement0/x2min=-0.5",
            "parthenon/static_refinement0/x2max=0.5",
            "conduction_analytic/ny=0",
            "conduction_analytic/amplitude=0.0",
        ],
    )


def analyze():
    logger.debug("Analyzing test " + __name__)
    data = phdf("build/src/" + problem_id + ".out1.final.phdf")
    if data.Coordinates != "UniformCylindrical":
        logger.warning("Skipping " + __name__ + " in a " + data.Coordinates + " build")
        return True

    temperature = data.Get("c.c.bulk.electron_temperature", flatten=False)
    errors = conduction.last_errors(problem_id)
    constant = conduction.within(
        logger, "max temperature change", np.max(np.abs(temperature - 1.0)), tolerance
    )
    l1 = conduction.within(logger, "temperature L1 error", errors["l1"], tolerance)
    conserved = conduction.check_energy(logger, errors, tolerance)
    return constant and l1 and conserved
